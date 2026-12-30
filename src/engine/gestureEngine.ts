import { clamp, distance, midpoint, Point, segmentsIntersect } from './geometry';
import { lengthToNote, NoteInfo, ScaleMode } from './music';

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface TrackedHand {
  /** Stable slot/spatial identifier (e.g. 'hand-0', 'hand-1', 'Left', 'Right'). */
  id: string;
  handedness: 'Left' | 'Right';
  /** 21 landmarks in canvas pixel coordinates (already mirrored). */
  landmarks: Point[];
  /** 21 landmarks normalized in [0, 1] space (already mirrored). */
  normalizedLandmarks: Point[];
  /** Optional 21 3D world landmarks (retained for extensibility). */
  worldLandmarks?: Point3D[];
}

export interface FrameInput {
  timestampMs: number;
  viewportWidth: number;
  viewportHeight: number;
  hands: TrackedHand[];
  faceCount: number;
}

export type EndpointSide = 'p1' | 'p2';

export interface PreviewString {
  p1: Point;
  p2: Point;
  lengthPx: number;
  note: NoteInfo;
  /** True when the string has enough span to anchor cleanly upon release. */
  ready: boolean;
}

export interface VirtualString {
  id: number;
  p1: Point;
  p2: Point;
  lengthPx: number;
  note: NoteInfo;
  createdAtMs: number;
  lastPluckMs: number;
  /** Current peak visual displacement in pixels (decays to 0). */
  amplitude: number;
  /** Vibration oscillator phase in radians. */
  phase: number;
  /** Position [0, 1] along the string where it was last plucked. */
  pluckT: number;
  /** Swipe direction (+1 or -1) used to deflect the string initially. */
  direction: 1 | -1;
  /** Glow intensity [0, 1] decaying after pluck. */
  glow: number;
}

export interface ActiveEndpointGrab {
  handId: string;
  stringId: number;
  side: EndpointSide;
  point: Point;
}

export interface HoveredEndpoint {
  stringId: number;
  side: EndpointSide;
  point: Point;
}

export interface SparkParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
}

export interface PluckEvent {
  stringId: number;
  note: NoteInfo;
  speedPxPerSec: number;
  velocityNorm: number;
  pluckT: number;
  pan: number;
  point: Point;
}

export interface HudLogEntry {
  left: string;
  right: string;
  kind: 'info' | 'pinch' | 'create' | 'pluck';
  timestampMs: number;
}

export interface PinchDebugState {
  handId: string;
  pinching: boolean;
  /** Smoothed scale-invariant 2D pinch gap. */
  gap: number;
  /** Normalized closeness [0, 1] where 1 = firmly pinched, 0 = open. */
  pinchStrength: number;
  pinchPoint: Point;
  /** Whether this hand is currently grabbing an existing string endpoint. */
  grabbingEndpoint: boolean;
}

export interface EngineSnapshot {
  strings: readonly VirtualString[];
  previewString: PreviewString | null;
  pinchStates: readonly PinchDebugState[];
  activeGrabs: readonly ActiveEndpointGrab[];
  hoveredEndpoints: readonly HoveredEndpoint[];
  sparks: readonly SparkParticle[];
  logs: readonly HudLogEntry[];
  scale: ScaleMode;
  handCount: number;
  pointCount: number;
  faceCount: number;
}

interface InternalHandMemory {
  pinching: boolean;
  smoothedGap: number;
  smoothedPinchPoint: Point;
  /** Last position while firmly pinched (used ONLY at commit to cancel opening-finger jerk). */
  firmPinchPoint: Point;
  belowOnSinceMs: number | null;
  aboveOffSinceMs: number | null;
  lastSeenMs: number;
  lastTipPositions: Map<number, Point>;
  lastTelemetryLogMs: number;
}

interface InternalEndpointGrab {
  handId: string;
  stringId: number;
  side: EndpointSide;
  lastNoteName: string;
  lastSeenMs: number;
}

export const ENGINE_CONFIG = {
  // Responsive 2D scale-invariant pinch thresholds (avoids noisy monocular Z-depth error)
  PINCH_ON: 0.34,
  PINCH_OFF: 0.48,
  // Light smoothing & short debounce for snappy, reliable pinch control
  GAP_EMA_ALPHA: 0.58,
  POINT_EMA_ALPHA: 0.68,
  PINCH_CONFIRM_MS: 20,
  PINCH_RELEASE_MS: 75,
  // String spans & tracking grace
  MIN_STRING_LENGTH_PX: 30,
  PULL_DROP_GRACE_MS: 150,
  // Deliberate endpoint grab radius (won't hijack two-hand mid-air string pulls)
  ENDPOINT_GRAB_RADIUS_PX: 36,
  ENDPOINT_HOVER_RADIUS_PX: 50,
  POINTER_GRAB_RADIUS_PX: 30,
  // Plucking & limits
  MAX_STRINGS: 12,
  MIN_FLICK_SPEED_PX_S: 220,
  PLUCK_COOLDOWN_MS: 95,
  POST_RELEASE_GRACE_MS: 180,
  MAX_LOG_ENTRIES: 10,
  MAX_FRAME_DT_MS: 180,
  STRUM_FINGERTIP_INDICES: [8, 12, 16, 20] as const,
};

const POINTER_HAND_ID = '__pointer__';

/**
 * Computes a tilt-resistant 2D pinch gap between thumb tip (4) and index tip (8) / DIP (7),
 * normalized against palm scale (max of wrist->middleMCP, wrist->indexMCP, knuckle width).
 * Catching both tip-to-tip and pad-to-pad contact avoids false drops on real webcams.
 */
function measurePinchGap2D(hand: TrackedHand): number {
  const lm = hand.landmarks;
  const palmScale = Math.max(
    distance(lm[0], lm[9]),
    distance(lm[0], lm[5]),
    distance(lm[5], lm[17]),
    1e-4,
  );
  const tipDist = distance(lm[4], lm[8]);
  const padDist = distance(lm[4], lm[7]) * 1.15;
  return Math.min(tipDist, padDist) / palmScale;
}

export class GestureEngine {
  private scale: ScaleMode = 'pentatonic';
  private strings: VirtualString[] = [];
  private previewString: PreviewString | null = null;
  private sparks: SparkParticle[] = [];
  private logs: HudLogEntry[] = [];
  private handMemory = new Map<string, InternalHandMemory>();
  private endpointGrabs = new Map<string, InternalEndpointGrab>();
  private hoveredEndpoints: HoveredEndpoint[] = [];
  private nextStringId = 1;

  // Two-hand pull state
  private wasPulling = false;
  private pullLastTwoHandMs = 0;
  private lastFirmPreview: PreviewString | null = null;

  private lastTimestampMs: number | null = null;
  private lastViewportWidth = 1280;
  private lastHandCount = 0;
  private lastPointCount = 0;
  private lastFaceCount = 0;
  private latestPinchStates: PinchDebugState[] = [];

  // Pointer (mouse/touch) demo mode state
  private pointerPullStart: Point | null = null;
  private pointerHover: HoveredEndpoint | null = null;

  public setScale(scale: ScaleMode): void {
    this.scale = scale;
    this.pushLog(`scale -> ${scale}`, 'active', 'info', this.lastTimestampMs ?? 0);
  }

  public getScale(): ScaleMode {
    return this.scale;
  }

  public clearStrings(): void {
    const count = this.strings.length;
    this.strings = [];
    this.previewString = null;
    this.lastFirmPreview = null;
    this.wasPulling = false;
    this.pointerPullStart = null;
    this.endpointGrabs.clear();
    this.hoveredEndpoints = [];
    this.pointerHover = null;
    if (count > 0) {
      this.pushLog(`cleared ${count} strings`, 'empty', 'info', this.lastTimestampMs ?? 0);
    }
  }

  public undoString(): void {
    const removed = this.strings.pop();
    if (removed) {
      for (const [handId, grab] of this.endpointGrabs.entries()) {
        if (grab.stringId === removed.id) {
          this.endpointGrabs.delete(handId);
        }
      }
      this.pushLog(
        `removed string ${removed.id}`,
        removed.note.name,
        'info',
        this.lastTimestampMs ?? 0,
      );
    }
  }

  public getSnapshot(): EngineSnapshot {
    const activeGrabs: ActiveEndpointGrab[] = [];
    for (const grab of this.endpointGrabs.values()) {
      const str = this.strings.find((s) => s.id === grab.stringId);
      if (!str) continue;
      activeGrabs.push({
        handId: grab.handId,
        stringId: grab.stringId,
        side: grab.side,
        point: grab.side === 'p1' ? str.p1 : str.p2,
      });
    }

    const hovers = [...this.hoveredEndpoints];
    if (this.pointerHover) {
      const exists = hovers.some(
        (h) =>
          h.stringId === this.pointerHover!.stringId &&
          h.side === this.pointerHover!.side,
      );
      if (!exists) hovers.push(this.pointerHover);
    }

    return {
      strings: this.strings,
      previewString: this.previewString,
      pinchStates: this.latestPinchStates,
      activeGrabs,
      hoveredEndpoints: hovers,
      sparks: this.sparks,
      logs: this.logs,
      scale: this.scale,
      handCount: this.lastHandCount,
      pointCount: this.lastPointCount,
      faceCount: this.lastFaceCount,
    };
  }

  public update(frame: FrameInput): PluckEvent[] {
    const { timestampMs, viewportWidth, hands, faceCount } = frame;
    const dtMs =
      this.lastTimestampMs === null
        ? 16.67
        : Math.max(1, timestampMs - this.lastTimestampMs);
    this.lastTimestampMs = timestampMs;
    this.lastViewportWidth = viewportWidth;
    this.lastHandCount = hands.length;
    this.lastPointCount = hands.reduce((acc, h) => acc + h.landmarks.length, 0);
    this.lastFaceCount = faceCount;

    const dtSec = Math.min(dtMs, 50) / 1000;
    this.stepPhysics(dtSec);

    const activeIds = new Set<string>();
    const justPinchedHands: string[] = [];
    const justReleasedHands = new Set<string>();
    const plucks: PluckEvent[] = [];

    // Pass 1: Update smoothing & pinch state for every visible hand first
    for (const hand of hands) {
      if (hand.landmarks.length < 21) continue;
      activeIds.add(hand.id);

      const rawGap = measurePinchGap2D(hand);
      const rawPinchPoint = midpoint(hand.landmarks[4], hand.landmarks[8]);

      let mem = this.handMemory.get(hand.id);
      if (!mem) {
        mem = {
          pinching: false,
          smoothedGap: rawGap,
          smoothedPinchPoint: { ...rawPinchPoint },
          firmPinchPoint: { ...rawPinchPoint },
          belowOnSinceMs: null,
          aboveOffSinceMs: null,
          lastSeenMs: timestampMs,
          lastTipPositions: new Map(),
          lastTelemetryLogMs: timestampMs,
        };
        this.handMemory.set(hand.id, mem);
        this.pushLog(
          `new hand, ${hand.landmarks.length} points`,
          'follow it',
          'info',
          timestampMs,
        );
      } else {
        const aGap = ENGINE_CONFIG.GAP_EMA_ALPHA;
        mem.smoothedGap = mem.smoothedGap * (1 - aGap) + rawGap * aGap;

        const aPt = ENGINE_CONFIG.POINT_EMA_ALPHA;
        mem.smoothedPinchPoint = {
          x: mem.smoothedPinchPoint.x * (1 - aPt) + rawPinchPoint.x * aPt,
          y: mem.smoothedPinchPoint.y * (1 - aPt) + rawPinchPoint.y * aPt,
        };
      }

      const wasPinching = mem.pinching;
      const gap = mem.smoothedGap;

      if (!wasPinching) {
        mem.aboveOffSinceMs = null;
        if (gap <= ENGINE_CONFIG.PINCH_ON) {
          if (mem.belowOnSinceMs === null) {
            mem.belowOnSinceMs = timestampMs;
          }
          if (timestampMs - mem.belowOnSinceMs >= ENGINE_CONFIG.PINCH_CONFIRM_MS) {
            mem.pinching = true;
            mem.firmPinchPoint = { ...mem.smoothedPinchPoint };
            mem.belowOnSinceMs = null;
            justPinchedHands.push(hand.id);
            this.pushLog(
              `fingers touch, gap ${gap.toFixed(2)}`,
              'pinch',
              'pinch',
              timestampMs,
            );
          }
        } else {
          mem.belowOnSinceMs = null;
        }
      } else {
        mem.belowOnSinceMs = null;
        // Keep firmPinchPoint updated while fingers aren't actively opening to release
        if (gap < ENGINE_CONFIG.PINCH_OFF) {
          mem.firmPinchPoint = { ...mem.smoothedPinchPoint };
          mem.aboveOffSinceMs = null;
        } else {
          if (mem.aboveOffSinceMs === null) {
            mem.aboveOffSinceMs = timestampMs;
          }
          if (timestampMs - mem.aboveOffSinceMs >= ENGINE_CONFIG.PINCH_RELEASE_MS) {
            mem.pinching = false;
            mem.aboveOffSinceMs = null;
            justReleasedHands.add(hand.id);
          }
        }
      }
    }

    // Count how many hands are currently pinched in total
    let totalPinchedCount = 0;
    for (const hand of hands) {
      if (this.handMemory.get(hand.id)?.pinching) totalPinchedCount++;
    }

    const freePinchedHands: Array<{
      id: string;
      livePoint: Point;
      firmPoint: Point;
      isFirm: boolean;
    }> = [];
    const pinchStates: PinchDebugState[] = [];
    const hovered: HoveredEndpoint[] = [];

    // Pass 2: Endpoint grabbing, hover highlights, strumming, and collecting free pinched hands
    for (const hand of hands) {
      if (hand.landmarks.length < 21) continue;
      const mem = this.handMemory.get(hand.id)!;

      // Single-hand pinch directly on an existing string end pin -> grab & shorten/retune it!
      // If both hands are already pinching simultaneously (and neither is grabbing), prioritize creating a new string.
      if (
        justPinchedHands.includes(hand.id) &&
        !this.wasPulling &&
        totalPinchedCount === 1
      ) {
        const target = this.findNearestEndpoint(
          mem.smoothedPinchPoint,
          ENGINE_CONFIG.ENDPOINT_GRAB_RADIUS_PX,
          hand.id,
        );
        if (target) {
          const str = this.strings.find((s) => s.id === target.stringId)!;
          this.endpointGrabs.set(hand.id, {
            handId: hand.id,
            stringId: target.stringId,
            side: target.side,
            lastNoteName: str.note.name,
            lastSeenMs: timestampMs,
          });
          this.pushLog(
            `grab string ${this.getStringOrdinal(str.id)} side`,
            `resize ${str.note.name}`,
            'pinch',
            timestampMs,
          );
        }
      }

      const activeGrab = this.endpointGrabs.get(hand.id);
      if (activeGrab) {
        if (justReleasedHands.has(hand.id) || !mem.pinching) {
          this.releaseEndpointGrab(hand.id, mem.firmPinchPoint, timestampMs);
        } else {
          activeGrab.lastSeenMs = timestampMs;
          // Follow LIVE smoothedPinchPoint smoothly while pinched so resizing never freezes
          this.applyEndpointMove(
            activeGrab,
            mem.smoothedPinchPoint,
            viewportWidth,
            timestampMs,
          );
        }
      } else if (!mem.pinching && !this.wasPulling) {
        const near = this.findNearestEndpoint(
          mem.smoothedPinchPoint,
          ENGINE_CONFIG.ENDPOINT_HOVER_RADIUS_PX,
          hand.id,
        );
        if (near) {
          hovered.push(near);
        }
      }

      // Periodic index-tip telemetry line
      if (
        timestampMs - mem.lastTelemetryLogMs >= 420 &&
        hand.normalizedLandmarks.length > 8
      ) {
        const normTip = hand.normalizedLandmarks[8];
        this.pushLog(
          `index tip ${normTip.x.toFixed(3)}, ${normTip.y.toFixed(3)}`,
          `gap ${mem.smoothedGap.toFixed(2)}`,
          'info',
          timestampMs,
        );
        mem.lastTelemetryLogMs = timestampMs;
      }

      const isGrabbingEndpoint = this.endpointGrabs.has(hand.id);
      const pinchStrength = clamp(
        (ENGINE_CONFIG.PINCH_OFF + 0.18 - mem.smoothedGap) /
          (ENGINE_CONFIG.PINCH_OFF + 0.18 - ENGINE_CONFIG.PINCH_ON),
        0,
        1,
      );

      pinchStates.push({
        handId: hand.id,
        pinching: mem.pinching,
        gap: mem.smoothedGap,
        pinchStrength,
        pinchPoint: mem.smoothedPinchPoint,
        grabbingEndpoint: isGrabbingEndpoint,
      });

      if (mem.pinching && !isGrabbingEndpoint) {
        freePinchedHands.push({
          id: hand.id,
          livePoint: mem.smoothedPinchPoint,
          firmPoint: mem.firmPinchPoint,
          isFirm: mem.smoothedGap < ENGINE_CONFIG.PINCH_OFF,
        });
      }

      // Check fingertip crossings against anchored strings
      const frameGapMs = timestampMs - mem.lastSeenMs;
      if (frameGapMs > 0 && frameGapMs <= ENGINE_CONFIG.MAX_FRAME_DT_MS) {
        for (const tipIdx of ENGINE_CONFIG.STRUM_FINGERTIP_INDICES) {
          if (isGrabbingEndpoint || (mem.pinching && tipIdx === 8)) {
            mem.lastTipPositions.set(tipIdx, hand.landmarks[tipIdx]);
            continue;
          }

          const curr = hand.landmarks[tipIdx];
          const prev = mem.lastTipPositions.get(tipIdx);
          if (prev) {
            const tipPlucks = this.checkSegmentPlucks(
              prev,
              curr,
              frameGapMs,
              timestampMs,
              viewportWidth,
            );
            plucks.push(...tipPlucks);
          }
          mem.lastTipPositions.set(tipIdx, curr);
        }
      } else {
        for (const tipIdx of ENGINE_CONFIG.STRUM_FINGERTIP_INDICES) {
          mem.lastTipPositions.set(tipIdx, hand.landmarks[tipIdx]);
        }
      }

      mem.lastSeenMs = timestampMs;
    }

    // Release endpoint grabs if their hand disappeared past grace window
    for (const [handId, grab] of this.endpointGrabs.entries()) {
      if (handId === POINTER_HAND_ID) continue;
      if (
        !activeIds.has(handId) &&
        timestampMs - grab.lastSeenMs > ENGINE_CONFIG.PULL_DROP_GRACE_MS
      ) {
        const mem = this.handMemory.get(handId);
        this.releaseEndpointGrab(handId, mem?.firmPinchPoint ?? null, timestampMs);
      }
    }

    // Prune stale hands that left the frame for > 600ms
    for (const [id, mem] of this.handMemory.entries()) {
      if (!activeIds.has(id) && timestampMs - mem.lastSeenMs > 600) {
        this.handMemory.delete(id);
      }
    }

    this.latestPinchStates = pinchStates;
    this.hoveredEndpoints = hovered;

    // Two-hand string pulling:
    // Whenever BOTH hands are pinched at ANY distance, immediately show a live string
    // between them and let the user freely stretch or shorten it until release.
    if (!this.pointerPullStart && !this.endpointGrabs.has(POINTER_HAND_ID)) {
      if (freePinchedHands.length >= 2) {
        const h1 = freePinchedHands[0];
        const h2 = freePinchedHands[1];
        const p1 = h1.livePoint;
        const p2 = h2.livePoint;
        const lengthPx = distance(p1, p2);
        const note = lengthToNote(lengthPx, viewportWidth, this.scale);

        if (!this.wasPulling) {
          this.wasPulling = true;
          this.pushLog('both hands pinch', 'pull a string', 'pinch', timestampMs);
        }

        this.pullLastTwoHandMs = timestampMs;
        const ready = lengthPx >= ENGINE_CONFIG.MIN_STRING_LENGTH_PX;

        this.previewString = {
          p1: { ...p1 },
          p2: { ...p2 },
          lengthPx,
          note,
          ready,
        };

        // Snapshot firm positions while neither hand is mid-release so letting go anchors cleanly
        if (h1.isFirm && h2.isFirm) {
          const firmLen = distance(h1.firmPoint, h2.firmPoint);
          this.lastFirmPreview = {
            p1: { ...h1.firmPoint },
            p2: { ...h2.firmPoint },
            lengthPx: firmLen,
            note: lengthToNote(firmLen, viewportWidth, this.scale),
            ready: firmLen >= ENGINE_CONFIG.MIN_STRING_LENGTH_PX,
          };
        }
      } else if (this.wasPulling) {
        // Brief grace period if MediaPipe dropped 1 hand for a single frame while pulling
        const oneHandMissingBriefly =
          hands.length < 2 &&
          timestampMs - this.pullLastTwoHandMs <= ENGINE_CONFIG.PULL_DROP_GRACE_MS;

        if (!oneHandMissingBriefly) {
          this.wasPulling = false;
          const candidate = this.lastFirmPreview ?? this.previewString;
          if (candidate && candidate.lengthPx >= ENGINE_CONFIG.MIN_STRING_LENGTH_PX) {
            this.commitString(candidate, timestampMs);
          }
          this.previewString = null;
          this.lastFirmPreview = null;
        }
      }
    }

    return plucks;
  }

  /** Mouse/touch demo mode: grabs a nearby string side to resize, or starts pulling a new string. */
  public startPointerPull(p: Point, timestampMs: number): void {
    const near = this.findNearestEndpoint(
      p,
      ENGINE_CONFIG.POINTER_GRAB_RADIUS_PX,
      POINTER_HAND_ID,
    );
    if (near) {
      const str = this.strings.find((s) => s.id === near.stringId)!;
      this.endpointGrabs.set(POINTER_HAND_ID, {
        handId: POINTER_HAND_ID,
        stringId: near.stringId,
        side: near.side,
        lastNoteName: str.note.name,
        lastSeenMs: timestampMs,
      });
      this.pointerHover = null;
      this.pushLog(
        `grab string ${this.getStringOrdinal(str.id)} side`,
        `resize ${str.note.name}`,
        'pinch',
        timestampMs,
      );
      return;
    }

    this.pointerPullStart = p;
    this.previewString = {
      p1: p,
      p2: p,
      lengthPx: 0,
      note: lengthToNote(0, this.lastViewportWidth, this.scale),
      ready: false,
    };
    this.pushLog('pointer drag', 'pull a string', 'pinch', timestampMs);
  }

  /** Mouse/touch demo mode: updates either an active endpoint resize or a new string preview. */
  public updatePointerPull(p: Point, viewportWidth: number, timestampMs = 0): void {
    this.lastViewportWidth = viewportWidth;

    const grab = this.endpointGrabs.get(POINTER_HAND_ID);
    if (grab) {
      const ts = timestampMs || (this.lastTimestampMs ?? 0);
      grab.lastSeenMs = ts;
      this.applyEndpointMove(grab, p, viewportWidth, ts);
      return;
    }

    if (!this.pointerPullStart) return;
    const lengthPx = distance(this.pointerPullStart, p);
    const note = lengthToNote(lengthPx, viewportWidth, this.scale);
    this.previewString = {
      p1: this.pointerPullStart,
      p2: p,
      lengthPx,
      note,
      ready: lengthPx >= ENGINE_CONFIG.MIN_STRING_LENGTH_PX,
    };
  }

  /** Mouse/touch demo mode: finishes endpoint resize or anchors the new string. */
  public endPointerPull(timestampMs: number): VirtualString | null {
    const grab = this.endpointGrabs.get(POINTER_HAND_ID);
    if (grab) {
      const str = this.strings.find((s) => s.id === grab.stringId) ?? null;
      this.releaseEndpointGrab(POINTER_HAND_ID, null, timestampMs);
      return str;
    }

    this.pointerPullStart = null;
    if (!this.previewString) return null;
    const committed = this.previewString.ready
      ? this.commitString(this.previewString, timestampMs)
      : null;
    this.previewString = null;
    return committed;
  }

  /** Mouse/touch demo mode: updates endpoint hover indicator when moving cursor. */
  public hoverPointer(p: Point | null): void {
    if (!p || this.pointerPullStart || this.endpointGrabs.has(POINTER_HAND_ID)) {
      this.pointerHover = null;
      return;
    }
    this.pointerHover = this.findNearestEndpoint(
      p,
      ENGINE_CONFIG.POINTER_GRAB_RADIUS_PX + 10,
      POINTER_HAND_ID,
    );
  }

  /** Mouse/touch demo mode: swipe cursor across anchored strings to strum. */
  public swipePointer(
    prev: Point,
    curr: Point,
    dtMs: number,
    timestampMs: number,
    viewportWidth: number,
  ): PluckEvent[] {
    if (this.pointerPullStart || this.endpointGrabs.has(POINTER_HAND_ID)) {
      return [];
    }
    const safeDt = Math.max(4, Math.min(dtMs, ENGINE_CONFIG.MAX_FRAME_DT_MS));
    return this.checkSegmentPlucks(prev, curr, safeDt, timestampMs, viewportWidth);
  }

  /** Advances string oscillation & spark particles. */
  public stepPhysics(dtSec: number): void {
    for (const s of this.strings) {
      if (s.amplitude > 0.05) {
        const angularFreq = 36 + (s.note.midi - 48) * 1.4;
        s.phase += angularFreq * dtSec;
        s.amplitude *= Math.exp(-4.6 * dtSec);
      } else {
        s.amplitude = 0;
      }

      if (s.glow > 0.01) {
        s.glow *= Math.exp(-3.4 * dtSec);
      } else {
        s.glow = 0;
      }
    }

    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const sp = this.sparks[i];
      sp.x += sp.vx * dtSec;
      sp.y += sp.vy * dtSec;
      sp.vx *= Math.exp(-4 * dtSec);
      sp.vy *= Math.exp(-4 * dtSec);
      sp.life -= dtSec;
      if (sp.life <= 0) {
        this.sparks.splice(i, 1);
      }
    }
  }

  private getStringOrdinal(stringId: number): number {
    const idx = this.strings.findIndex((s) => s.id === stringId);
    return idx >= 0 ? idx + 1 : stringId;
  }

  private findNearestEndpoint(
    point: Point,
    maxRadiusPx: number,
    requestingHandId: string,
  ): HoveredEndpoint | null {
    let best: HoveredEndpoint | null = null;
    let bestDist = maxRadiusPx;

    for (const s of this.strings) {
      for (const side of ['p1', 'p2'] as const) {
        let heldByOther = false;
        for (const [handId, grab] of this.endpointGrabs.entries()) {
          if (
            handId !== requestingHandId &&
            grab.stringId === s.id &&
            grab.side === side
          ) {
            heldByOther = true;
            break;
          }
        }
        if (heldByOther) continue;

        const ep = side === 'p1' ? s.p1 : s.p2;
        const d = distance(point, ep);
        if (d <= bestDist) {
          bestDist = d;
          best = { stringId: s.id, side, point: ep };
        }
      }
    }

    return best;
  }

  private applyEndpointMove(
    grab: InternalEndpointGrab,
    targetPoint: Point,
    viewportWidth: number,
    timestampMs: number,
  ): void {
    const str = this.strings.find((s) => s.id === grab.stringId);
    if (!str) {
      this.endpointGrabs.delete(grab.handId);
      return;
    }

    const anchor = grab.side === 'p1' ? str.p2 : str.p1;
    const dx = targetPoint.x - anchor.x;
    const dy = targetPoint.y - anchor.y;
    const rawDist = Math.hypot(dx, dy);

    let nextPoint: Point;
    if (rawDist < ENGINE_CONFIG.MIN_STRING_LENGTH_PX) {
      const prevMoving = grab.side === 'p1' ? str.p1 : str.p2;
      const fallbackDx = prevMoving.x - anchor.x;
      const fallbackDy = prevMoving.y - anchor.y;
      const dirX =
        rawDist > 1e-3
          ? dx / rawDist
          : fallbackDx / Math.max(Math.hypot(fallbackDx, fallbackDy), 1);
      const dirY =
        rawDist > 1e-3
          ? dy / rawDist
          : fallbackDy / Math.max(Math.hypot(fallbackDx, fallbackDy), 1);
      nextPoint = {
        x: anchor.x + dirX * ENGINE_CONFIG.MIN_STRING_LENGTH_PX,
        y: anchor.y + dirY * ENGINE_CONFIG.MIN_STRING_LENGTH_PX,
      };
    } else {
      nextPoint = { x: targetPoint.x, y: targetPoint.y };
    }

    if (grab.side === 'p1') {
      str.p1 = nextPoint;
    } else {
      str.p2 = nextPoint;
    }

    str.lengthPx = distance(str.p1, str.p2);
    const nextNote = lengthToNote(str.lengthPx, viewportWidth, this.scale);
    str.note = nextNote;
    str.glow = Math.max(str.glow, 0.45);

    if (nextNote.name !== grab.lastNoteName) {
      grab.lastNoteName = nextNote.name;
      str.glow = 0.85;
      this.pushLog(
        `resize ${Math.round(str.lengthPx)} px`,
        `string ${this.getStringOrdinal(str.id)} -> ${nextNote.name}`,
        'create',
        timestampMs,
      );
    }
  }

  private releaseEndpointGrab(
    handId: string,
    finalFirmPoint: Point | null,
    timestampMs: number,
  ): void {
    const grab = this.endpointGrabs.get(handId);
    if (!grab) return;
    this.endpointGrabs.delete(handId);

    const str = this.strings.find((s) => s.id === grab.stringId);
    if (!str) return;

    if (finalFirmPoint) {
      this.applyEndpointMove(grab, finalFirmPoint, this.lastViewportWidth, timestampMs);
    }

    str.amplitude = Math.max(str.amplitude, 4);
    str.glow = 0.75;
    str.lastPluckMs = Math.max(str.lastPluckMs, timestampMs);
    this.pushLog(
      `set side, ${Math.round(str.lengthPx)} px`,
      `string ${this.getStringOrdinal(str.id)} is ${str.note.name}`,
      'create',
      timestampMs,
    );
  }

  private commitString(preview: PreviewString, timestampMs: number): VirtualString | null {
    if (preview.lengthPx < ENGINE_CONFIG.MIN_STRING_LENGTH_PX) {
      return null;
    }

    if (this.strings.length >= ENGINE_CONFIG.MAX_STRINGS) {
      this.strings.shift();
    }

    const created: VirtualString = {
      id: this.nextStringId++,
      p1: { ...preview.p1 },
      p2: { ...preview.p2 },
      lengthPx: preview.lengthPx,
      note: preview.note,
      createdAtMs: timestampMs,
      lastPluckMs: -Infinity,
      amplitude: 6,
      phase: 0,
      pluckT: 0.5,
      direction: 1,
      glow: 0.75,
    };

    this.strings.push(created);
    this.pushLog(
      `let go, ${Math.round(preview.lengthPx)} px`,
      `string ${this.strings.length} is ${preview.note.name}`,
      'create',
      timestampMs,
    );
    return created;
  }

  private checkSegmentPlucks(
    prev: Point,
    curr: Point,
    dtMs: number,
    timestampMs: number,
    viewportWidth: number,
  ): PluckEvent[] {
    const moveDist = distance(prev, curr);
    if (moveDist < 1) return [];

    const speedPxPerSec = moveDist / (dtMs / 1000);
    if (speedPxPerSec < ENGINE_CONFIG.MIN_FLICK_SPEED_PX_S) {
      return [];
    }

    const events: PluckEvent[] = [];

    for (const s of this.strings) {
      if (timestampMs - s.createdAtMs < ENGINE_CONFIG.POST_RELEASE_GRACE_MS) {
        continue;
      }
      if (timestampMs - s.lastPluckMs < ENGINE_CONFIG.PLUCK_COOLDOWN_MS) {
        continue;
      }

      const hit = segmentsIntersect(prev, curr, s.p1, s.p2);
      if (!hit) continue;

      const velocityNorm = clamp((speedPxPerSec - 200) / 2800, 0.25, 1);
      s.lastPluckMs = timestampMs;
      s.amplitude = 10 + velocityNorm * 24;
      s.phase = 0;
      s.pluckT = clamp(hit.tB, 0.1, 0.9);
      s.direction = hit.direction;
      s.glow = 1;

      this.spawnSparks(hit.point, velocityNorm);

      const pan = clamp((hit.point.x / Math.max(viewportWidth, 1)) * 2 - 1, -0.85, 0.85);
      const event: PluckEvent = {
        stringId: s.id,
        note: s.note,
        speedPxPerSec,
        velocityNorm,
        pluckT: s.pluckT,
        pan,
        point: hit.point,
      };
      events.push(event);

      this.pushLog(
        `flick ${Math.round(speedPxPerSec)} px/s`,
        `play ${s.note.name}`,
        'pluck',
        timestampMs,
      );
    }

    return events;
  }

  private spawnSparks(origin: Point, velocityNorm: number): void {
    const count = Math.round(5 + velocityNorm * 7);
    for (let i = 0; i < count; i++) {
      const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.6;
      const speed = 45 + Math.random() * (110 + velocityNorm * 140);
      const maxLife = 0.22 + Math.random() * 0.22;
      this.sparks.push({
        x: origin.x,
        y: origin.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        life: maxLife,
        maxLife,
      });
    }
    if (this.sparks.length > 90) {
      this.sparks.splice(0, this.sparks.length - 90);
    }
  }

  private pushLog(
    left: string,
    right: string,
    kind: HudLogEntry['kind'],
    timestampMs: number,
  ): void {
    this.logs.push({ left, right, kind, timestampMs });
    if (this.logs.length > ENGINE_CONFIG.MAX_LOG_ENTRIES) {
      this.logs.shift();
    }
  }
}

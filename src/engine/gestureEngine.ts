import { clamp, distance, midpoint, Point, segmentsIntersect } from './geometry';
import { lengthToNote, NoteInfo, ScaleMode } from './music';

export interface TrackedHand {
  /** Stable slot/handedness identifier (e.g. 'Left', 'Right'). */
  id: string;
  handedness: 'Left' | 'Right';
  /** 21 landmarks in canvas pixel coordinates (already mirrored). */
  landmarks: Point[];
  /** 21 landmarks normalized in [0, 1] space (already mirrored). */
  normalizedLandmarks: Point[];
}

export interface FrameInput {
  timestampMs: number;
  viewportWidth: number;
  viewportHeight: number;
  hands: TrackedHand[];
  faceCount: number;
}

export interface PreviewString {
  p1: Point;
  p2: Point;
  lengthPx: number;
  note: NoteInfo;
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
  gap: number;
  pinchPoint: Point;
}

export interface EngineSnapshot {
  strings: readonly VirtualString[];
  previewString: PreviewString | null;
  pinchStates: readonly PinchDebugState[];
  sparks: readonly SparkParticle[];
  logs: readonly HudLogEntry[];
  scale: ScaleMode;
  handCount: number;
  pointCount: number;
  faceCount: number;
}

interface InternalHandMemory {
  pinching: boolean;
  gap: number;
  lastSeenMs: number;
  lastTipPositions: Map<number, Point>;
  lastTelemetryLogMs: number;
}

export const ENGINE_CONFIG = {
  PINCH_ON: 0.24,
  PINCH_OFF: 0.32,
  MIN_STRING_LENGTH_PX: 80,
  MAX_STRINGS: 12,
  MIN_FLICK_SPEED_PX_S: 220,
  PLUCK_COOLDOWN_MS: 95,
  POST_RELEASE_GRACE_MS: 180,
  MAX_LOG_ENTRIES: 10,
  MAX_FRAME_DT_MS: 180,
  STRUM_FINGERTIP_INDICES: [8, 12, 16, 20] as const,
};

export class GestureEngine {
  private scale: ScaleMode = 'pentatonic';
  private strings: VirtualString[] = [];
  private previewString: PreviewString | null = null;
  private sparks: SparkParticle[] = [];
  private logs: HudLogEntry[] = [];
  private handMemory = new Map<string, InternalHandMemory>();
  private nextStringId = 1;
  private wasPulling = false;
  private lastTimestampMs: number | null = null;
  private lastViewportWidth = 1280;
  private lastHandCount = 0;
  private lastPointCount = 0;
  private lastFaceCount = 0;
  private latestPinchStates: PinchDebugState[] = [];

  // Pointer (mouse/touch) demo mode state
  private pointerPullStart: Point | null = null;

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
    this.wasPulling = false;
    this.pointerPullStart = null;
    if (count > 0) {
      this.pushLog(`cleared ${count} strings`, 'empty', 'info', this.lastTimestampMs ?? 0);
    }
  }

  public undoString(): void {
    const removed = this.strings.pop();
    if (removed) {
      this.pushLog(`removed string ${removed.id}`, removed.note.name, 'info', this.lastTimestampMs ?? 0);
    }
  }

  public getSnapshot(): EngineSnapshot {
    return {
      strings: this.strings,
      previewString: this.previewString,
      pinchStates: this.latestPinchStates,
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
    const pinchedHands: Array<{ id: string; point: Point }> = [];
    const pinchStates: PinchDebugState[] = [];
    const plucks: PluckEvent[] = [];

    for (const hand of hands) {
      if (hand.landmarks.length < 21) continue;
      activeIds.add(hand.id);

      let mem = this.handMemory.get(hand.id);
      if (!mem) {
        mem = {
          pinching: false,
          gap: 1,
          lastSeenMs: timestampMs,
          lastTipPositions: new Map(),
          lastTelemetryLogMs: timestampMs,
        };
        this.handMemory.set(hand.id, mem);
        this.pushLog(`new hand, ${hand.landmarks.length} points`, 'follow it', 'info', timestampMs);
      }

      const wrist = hand.landmarks[0];
      const thumbTip = hand.landmarks[4];
      const indexTip = hand.landmarks[8];
      const middleMcp = hand.landmarks[9];

      const palmScale = Math.max(distance(wrist, middleMcp), 1e-4);
      const gap = distance(thumbTip, indexTip) / palmScale;
      const pinchPoint = midpoint(thumbTip, indexTip);

      const wasPinching = mem.pinching;
      if (!wasPinching && gap <= ENGINE_CONFIG.PINCH_ON) {
        mem.pinching = true;
        this.pushLog(`fingers touch, gap ${gap.toFixed(2)}`, 'pinch', 'pinch', timestampMs);
      } else if (wasPinching && gap >= ENGINE_CONFIG.PINCH_OFF) {
        mem.pinching = false;
      }
      mem.gap = gap;

      // Periodic index-tip telemetry line (matches the reel HUD rhythm without flooding)
      if (
        timestampMs - mem.lastTelemetryLogMs >= 420 &&
        hand.normalizedLandmarks.length > 8
      ) {
        const normTip = hand.normalizedLandmarks[8];
        this.pushLog(
          `index tip ${normTip.x.toFixed(3)}, ${normTip.y.toFixed(3)}`,
          `gap ${gap.toFixed(2)}`,
          'info',
          timestampMs,
        );
        mem.lastTelemetryLogMs = timestampMs;
      }

      pinchStates.push({
        handId: hand.id,
        pinching: mem.pinching,
        gap,
        pinchPoint,
      });

      if (mem.pinching) {
        pinchedHands.push({ id: hand.id, point: pinchPoint });
      }

      // Check fingertip crossings against anchored strings
      const frameGapMs = timestampMs - mem.lastSeenMs;
      if (frameGapMs > 0 && frameGapMs <= ENGINE_CONFIG.MAX_FRAME_DT_MS) {
        for (const tipIdx of ENGINE_CONFIG.STRUM_FINGERTIP_INDICES) {
          // Do not trigger plucks with the index finger while actively pinching a string
          if (mem.pinching && tipIdx === 8) {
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

    // Prune stale hands that left the frame for > 600ms
    for (const [id, mem] of this.handMemory.entries()) {
      if (!activeIds.has(id) && timestampMs - mem.lastSeenMs > 600) {
        this.handMemory.delete(id);
      }
    }

    this.latestPinchStates = pinchStates;

    // Two-hand string pulling state machine (only when not mid-mouse-pull)
    if (!this.pointerPullStart) {
      if (pinchedHands.length >= 2) {
        const p1 = pinchedHands[0].point;
        const p2 = pinchedHands[1].point;
        const lengthPx = distance(p1, p2);
        const note = lengthToNote(lengthPx, viewportWidth, this.scale);
        this.previewString = { p1, p2, lengthPx, note };

        if (!this.wasPulling) {
          this.wasPulling = true;
          this.pushLog('both hands pinch', 'pull a string', 'pinch', timestampMs);
        }
      } else if (this.wasPulling) {
        this.wasPulling = false;
        if (this.previewString) {
          this.commitString(this.previewString, timestampMs);
          this.previewString = null;
        }
      }
    }

    return plucks;
  }

  /** Mouse/touch demo mode: start pulling a virtual string from p1. */
  public startPointerPull(p: Point, timestampMs: number): void {
    this.pointerPullStart = p;
    this.previewString = {
      p1: p,
      p2: p,
      lengthPx: 0,
      note: lengthToNote(0, this.lastViewportWidth, this.scale),
    };
    this.pushLog('pointer drag', 'pull a string', 'pinch', timestampMs);
  }

  /** Mouse/touch demo mode: stretch preview string to p2. */
  public updatePointerPull(p: Point, viewportWidth: number): void {
    if (!this.pointerPullStart) return;
    this.lastViewportWidth = viewportWidth;
    const lengthPx = distance(this.pointerPullStart, p);
    const note = lengthToNote(lengthPx, viewportWidth, this.scale);
    this.previewString = {
      p1: this.pointerPullStart,
      p2: p,
      lengthPx,
      note,
    };
  }

  /** Mouse/touch demo mode: release pointer to anchor the string. */
  public endPointerPull(timestampMs: number): VirtualString | null {
    this.pointerPullStart = null;
    if (!this.previewString) return null;
    const committed = this.commitString(this.previewString, timestampMs);
    this.previewString = null;
    return committed;
  }

  /** Mouse/touch demo mode: swipe cursor across anchored strings to strum. */
  public swipePointer(
    prev: Point,
    curr: Point,
    dtMs: number,
    timestampMs: number,
    viewportWidth: number,
  ): PluckEvent[] {
    if (this.pointerPullStart) return [];
    const safeDt = Math.max(4, Math.min(dtMs, ENGINE_CONFIG.MAX_FRAME_DT_MS));
    return this.checkSegmentPlucks(prev, curr, safeDt, timestampMs, viewportWidth);
  }

  /** Advances string oscillation & spark particles (also usable in demo mode without hands). */
  public stepPhysics(dtSec: number): void {
    for (const s of this.strings) {
      if (s.amplitude > 0.05) {
        // Higher-pitched strings visibly vibrate slightly faster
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
      amplitude: 6, // tiny snap-in settle vibration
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

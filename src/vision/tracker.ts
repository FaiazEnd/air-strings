import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
} from '@mediapipe/tasks-vision';
import type { Point } from '../engine/geometry';
import type { TrackedHand } from '../engine/gestureEngine';

const WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export interface CoverRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface TrackingFrameResult {
  hands: TrackedHand[];
  facePoints: Point[];
  faceCount: number;
  inferenceMs: number;
}

export function computeCoverRect(
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number,
): CoverRect {
  if (srcWidth <= 0 || srcHeight <= 0) {
    return { x: 0, y: 0, width: dstWidth, height: dstHeight };
  }
  const srcAspect = srcWidth / srcHeight;
  const dstAspect = dstWidth / dstHeight;

  let width = dstWidth;
  let height = dstHeight;
  if (dstAspect > srcAspect) {
    width = dstWidth;
    height = dstWidth / srcAspect;
  } else {
    height = dstHeight;
    width = dstHeight * srcAspect;
  }

  return {
    x: (dstWidth - width) * 0.5,
    y: (dstHeight - height) * 0.5,
    width,
    height,
  };
}

interface PrevHandTrack {
  id: string;
  center: Point;
  lastSeenMs: number;
}

export class VisionTracker {
  private fileset: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null =
    null;
  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private faceEnabled = false;
  private faceLoading = false;
  private lastVideoTime = -1;
  private prevHands: PrevHandTrack[] = [];
  private lastResult: TrackingFrameResult = {
    hands: [],
    facePoints: [],
    faceCount: 0,
    inferenceMs: 0,
  };

  public async init(onStatus?: (msg: string) => void): Promise<void> {
    if (this.handLandmarker) return;

    onStatus?.('Loading MediaPipe WASM runtime...');
    this.fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);

    onStatus?.('Loading pre-trained Hand Landmarker (~7.5 MB)...');
    this.handLandmarker = await this.createHandLandmarker('GPU').catch(() =>
      this.createHandLandmarker('CPU'),
    );
  }

  private async createHandLandmarker(
    delegate: 'GPU' | 'CPU',
  ): Promise<HandLandmarker> {
    if (!this.fileset) throw new Error('MediaPipe fileset not initialized');
    return HandLandmarker.createFromOptions(this.fileset, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.4,
      minTrackingConfidence: 0.35,
    });
  }

  public async setFaceEnabled(enabled: boolean): Promise<boolean> {
    this.faceEnabled = enabled;
    if (enabled && !this.faceLandmarker && !this.faceLoading && this.fileset) {
      this.faceLoading = true;
      try {
        this.faceLandmarker = await this.createFaceLandmarker('GPU').catch(() =>
          this.createFaceLandmarker('CPU'),
        );
      } catch (err) {
        console.warn('FaceLandmarker unavailable:', err);
        this.faceEnabled = false;
      } finally {
        this.faceLoading = false;
      }
    }
    return this.faceEnabled;
  }

  private async createFaceLandmarker(
    delegate: 'GPU' | 'CPU',
  ): Promise<FaceLandmarker> {
    if (!this.fileset) throw new Error('MediaPipe fileset not initialized');
    return FaceLandmarker.createFromOptions(this.fileset, {
      baseOptions: {
        modelAssetPath: FACE_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  public isFaceEnabled(): boolean {
    return this.faceEnabled;
  }

  public detect(
    video: HTMLVideoElement,
    timestampMs: number,
    coverRect: CoverRect,
  ): TrackingFrameResult {
    if (
      !this.handLandmarker ||
      video.readyState < 2 ||
      video.videoWidth === 0
    ) {
      return this.lastResult;
    }

    if (video.currentTime === this.lastVideoTime) {
      return this.lastResult;
    }
    this.lastVideoTime = video.currentTime;

    const t0 = performance.now();
    const handRes = this.handLandmarker.detectForVideo(video, timestampMs);

    const rawDetected: Array<{
      handedness: 'Left' | 'Right';
      landmarks: Point[];
      normalizedLandmarks: Point[];
      worldLandmarks?: Array<{ x: number; y: number; z: number }>;
      center: Point;
    }> = [];

    for (let i = 0; i < (handRes.landmarks?.length ?? 0); i++) {
      const rawLandmarks = handRes.landmarks[i];
      const rawWorldLandmarks = handRes.worldLandmarks?.[i];
      const rawHandedness =
        handRes.handedness?.[i]?.[0]?.categoryName ??
        handRes.handednesses?.[i]?.[0]?.categoryName ??
        (i === 0 ? 'Right' : 'Left');
      const handedness: 'Left' | 'Right' =
        rawHandedness === 'Left' ? 'Left' : 'Right';

      const normalizedLandmarks: Point[] = [];
      const landmarks: Point[] = [];

      for (const lm of rawLandmarks) {
        const mx = 1 - lm.x;
        const my = lm.y;
        normalizedLandmarks.push({ x: mx, y: my });
        landmarks.push({
          x: coverRect.x + mx * coverRect.width,
          y: coverRect.y + my * coverRect.height,
        });
      }

      const worldLandmarks = rawWorldLandmarks?.map((w) => ({
        x: -w.x,
        y: w.y,
        z: w.z,
      }));

      // Palm center (midpoint of wrist 0 and middle MCP 9) for stable spatial identity tracking
      const center: Point =
        landmarks.length > 9
          ? {
              x: (landmarks[0].x + landmarks[9].x) * 0.5,
              y: (landmarks[0].y + landmarks[9].y) * 0.5,
            }
          : landmarks[0] ?? { x: 0, y: 0 };

      rawDetected.push({
        handedness,
        landmarks,
        normalizedLandmarks,
        worldLandmarks,
        center,
      });
    }

    const hands = this.assignStableHandIds(rawDetected, timestampMs);

    let facePoints: Point[] = [];
    let faceCount = 0;

    if (this.faceEnabled && this.faceLandmarker) {
      const faceRes = this.faceLandmarker.detectForVideo(video, timestampMs);
      const firstFace = faceRes.faceLandmarks?.[0];
      if (firstFace && firstFace.length > 0) {
        faceCount = faceRes.faceLandmarks.length;
        // Sample every 5th landmark for the crisp minimal face-dot look in the reel
        facePoints = [];
        for (let i = 0; i < firstFace.length; i += 5) {
          const lm = firstFace[i];
          facePoints.push({
            x: coverRect.x + (1 - lm.x) * coverRect.width,
            y: coverRect.y + lm.y * coverRect.height,
          });
        }
      }
    }

    const inferenceMs = performance.now() - t0;
    this.lastResult = { hands, facePoints, faceCount, inferenceMs };
    return this.lastResult;
  }

  /**
   * Matches detected hands to prior frame positions so MediaPipe Left/Right label
   * flips never reset a hand's pinch state or drop a string mid-pull.
   */
  private assignStableHandIds(
    detected: Array<{
      handedness: 'Left' | 'Right';
      landmarks: Point[];
      normalizedLandmarks: Point[];
      worldLandmarks?: Array<{ x: number; y: number; z: number }>;
      center: Point;
    }>,
    timestampMs: number,
  ): TrackedHand[] {
    const MAX_MATCH_DIST = 260;
    const recentPrev = this.prevHands.filter((p) => timestampMs - p.lastSeenMs <= 450);

    const assignedIds = new Array<string>(detected.length).fill('');
    const usedPrev = new Set<string>();

    const dist2 = (a: Point, b: Point) => Math.hypot(b.x - a.x, b.y - a.y);

    if (detected.length === 2 && recentPrev.length === 2) {
      // Optimal 2x2 assignment
      const direct =
        dist2(detected[0].center, recentPrev[0].center) +
        dist2(detected[1].center, recentPrev[1].center);
      const swapped =
        dist2(detected[0].center, recentPrev[1].center) +
        dist2(detected[1].center, recentPrev[0].center);

      const pairs: Array<[number, number]> =
        direct <= swapped
          ? [
              [0, 0],
              [1, 1],
            ]
          : [
              [0, 1],
              [1, 0],
            ];

      for (const [dIdx, pIdx] of pairs) {
        if (dist2(detected[dIdx].center, recentPrev[pIdx].center) <= MAX_MATCH_DIST) {
          assignedIds[dIdx] = recentPrev[pIdx].id;
          usedPrev.add(recentPrev[pIdx].id);
        }
      }
    } else {
      for (let i = 0; i < detected.length; i++) {
        let bestId = '';
        let bestDist = MAX_MATCH_DIST;
        for (const p of recentPrev) {
          if (usedPrev.has(p.id)) continue;
          const d = dist2(detected[i].center, p.center);
          if (d < bestDist) {
            bestDist = d;
            bestId = p.id;
          }
        }
        if (bestId) {
          assignedIds[i] = bestId;
          usedPrev.add(bestId);
        }
      }
    }

    const activeIds = new Set(assignedIds.filter(Boolean));
    for (let i = 0; i < detected.length; i++) {
      if (!assignedIds[i]) {
        const fallback = !activeIds.has('hand-0') ? 'hand-0' : 'hand-1';
        assignedIds[i] = fallback;
        activeIds.add(fallback);
      }
    }

    // Update tracking memory
    const nextPrev = new Map<string, PrevHandTrack>();
    for (const p of recentPrev) {
      nextPrev.set(p.id, p);
    }
    const result: TrackedHand[] = [];
    for (let i = 0; i < detected.length; i++) {
      const d = detected[i];
      const id = assignedIds[i];
      nextPrev.set(id, { id, center: d.center, lastSeenMs: timestampMs });
      result.push({
        id,
        handedness: d.handedness,
        landmarks: d.landmarks,
        normalizedLandmarks: d.normalizedLandmarks,
        worldLandmarks: d.worldLandmarks,
      });
    }
    this.prevHands = Array.from(nextPrev.values());
    return result;
  }

  public dispose(): void {
    this.handLandmarker?.close();
    this.faceLandmarker?.close();
    this.handLandmarker = null;
    this.faceLandmarker = null;
  }
}

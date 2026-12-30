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

export class VisionTracker {
  private fileset: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null =
    null;
  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private faceEnabled = false;
  private faceLoading = false;
  private lastVideoTime = -1;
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
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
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

    const hands: TrackedHand[] = [];
    const seenSlots = new Map<string, number>();

    for (let i = 0; i < (handRes.landmarks?.length ?? 0); i++) {
      const rawLandmarks = handRes.landmarks[i];
      const rawWorldLandmarks = handRes.worldLandmarks?.[i];
      const rawHandedness =
        handRes.handedness?.[i]?.[0]?.categoryName ??
        handRes.handednesses?.[i]?.[0]?.categoryName ??
        (i === 0 ? 'Right' : 'Left');
      // Because video is mirrored, MediaPipe's 'Left'/'Right' maps naturally to user's hands
      const handedness: 'Left' | 'Right' =
        rawHandedness === 'Left' ? 'Left' : 'Right';

      const slotCount = seenSlots.get(handedness) ?? 0;
      seenSlots.set(handedness, slotCount + 1);
      const id = slotCount === 0 ? handedness : `${handedness}-${slotCount}`;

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

      hands.push({
        id,
        handedness,
        landmarks,
        normalizedLandmarks,
        worldLandmarks,
      });
    }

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

  public dispose(): void {
    this.handLandmarker?.close();
    this.faceLandmarker?.close();
    this.handLandmarker = null;
    this.faceLandmarker = null;
  }
}

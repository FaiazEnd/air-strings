import { describe, expect, it } from 'vitest';
import {
  ENGINE_CONFIG,
  GestureEngine,
  Point3D,
  TrackedHand,
} from '../src/engine/gestureEngine';
import type { Point } from '../src/engine/geometry';

/** Helper that builds a synthetic 21-point hand with controlled pinch gap and optional 3D world landmarks. */
function makeHand(
  id: 'Left' | 'Right',
  indexTip: Point,
  pinchGapRatio: number,
  options?: {
    palmSize?: number;
    worldGapRatio?: number;
    fist?: boolean;
  },
): TrackedHand {
  const palmSize = options?.palmSize ?? 100;
  const landmarks: Point[] = Array.from({ length: 21 }, () => ({
    x: indexTip.x,
    y: indexTip.y + palmSize,
  }));

  // Wrist (0), Index MCP (5), Middle MCP (9), Pinky MCP (17)
  landmarks[0] = { x: indexTip.x, y: indexTip.y + palmSize * 1.5 };
  landmarks[5] = { x: indexTip.x - palmSize * 0.35, y: indexTip.y + palmSize * 0.55 };
  landmarks[9] = { x: indexTip.x, y: indexTip.y + palmSize * 0.5 };
  landmarks[17] = { x: indexTip.x + palmSize * 0.45, y: indexTip.y + palmSize * 0.6 };

  // PIP joints (6, 10, 14) closer to wrist than extended fingertips
  landmarks[6] = { x: indexTip.x - 10, y: indexTip.y + palmSize * 0.35 };
  landmarks[10] = { x: indexTip.x + 15, y: indexTip.y + palmSize * 0.35 };
  landmarks[14] = { x: indexTip.x + 35, y: indexTip.y + palmSize * 0.4 };

  // Fingertips (8, 12, 16, 20)
  landmarks[8] = options?.fist
    ? { x: indexTip.x, y: indexTip.y + palmSize * 1.1 }
    : { ...indexTip };
  landmarks[4] = {
    x: landmarks[8].x,
    y: landmarks[8].y + pinchGapRatio * palmSize,
  };
  landmarks[12] = options?.fist
    ? { x: indexTip.x + 15, y: indexTip.y + palmSize * 1.15 }
    : { x: indexTip.x + 25, y: indexTip.y - 10 };
  landmarks[16] = options?.fist
    ? { x: indexTip.x + 35, y: indexTip.y + palmSize * 1.15 }
    : { x: indexTip.x + 45, y: indexTip.y };
  landmarks[20] = { x: indexTip.x + 65, y: indexTip.y + 10 };

  const normalizedLandmarks = landmarks.map((p) => ({
    x: p.x / 1280,
    y: p.y / 720,
  }));

  let worldLandmarks: Point3D[] | undefined;
  if (options?.worldGapRatio !== undefined) {
    const scale = 0.09; // ~9cm palm
    worldLandmarks = landmarks.map((p) => ({
      x: (p.x - indexTip.x) / palmSize * scale,
      y: (p.y - indexTip.y) / palmSize * scale,
      z: 0,
    }));
    worldLandmarks[4] = {
      x: worldLandmarks[8].x,
      y: worldLandmarks[8].y,
      z: options.worldGapRatio * scale,
    };
  }

  return { id, handedness: id, landmarks, normalizedLandmarks, worldLandmarks };
}

/** Runs multiple frames at 30fps (33ms step) to advance smoothing + debounce timers naturally. */
function runFrames(
  engine: GestureEngine,
  startMs: number,
  count: number,
  makeFrameHands: (i: number) => TrackedHand[],
): number {
  let t = startMs;
  for (let i = 0; i < count; i++) {
    engine.update({
      timestampMs: t,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: makeFrameHands(i),
      faceCount: 0,
    });
    t += 33;
  }
  return t;
}

describe('GestureEngine', () => {
  it('pulls a preview string after confirmed intentional pinch and anchors it on release', () => {
    const engine = new GestureEngine();
    engine.setScale('chromatic');

    // Open hands enter
    let t = runFrames(engine, 100, 3, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.75),
      makeHand('Right', { x: 700, y: 300 }, 0.75),
    ]);
    expect(engine.getSnapshot().previewString).toBeNull();

    // Both hands pinch and hold past PINCH_CONFIRM_MS + MIN_PULL_HOLD_MS
    t = runFrames(engine, t, 10, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.12),
      makeHand('Right', { x: 700, y: 300 }, 0.12),
    ]);
    const pulling = engine.getSnapshot();
    expect(pulling.previewString).not.toBeNull();
    expect(pulling.previewString!.ready).toBe(true);
    expect(pulling.previewString!.lengthPx).toBeCloseTo(400, 0);
    expect(pulling.logs.some((l) => l.right === 'pull a string')).toBe(true);

    // 1-frame MediaPipe drop of 1 hand should NOT prematurely commit the string
    engine.update({
      timestampMs: t,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Left', { x: 300, y: 300 }, 0.12)],
      faceCount: 0,
    });
    t += 33;
    expect(engine.getSnapshot().strings).toHaveLength(0);
    expect(engine.getSnapshot().previewString).not.toBeNull();

    // Both hands back, then cleanly release past PINCH_RELEASE_MS -> commits string!
    t = runFrames(engine, t, 2, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.12),
      makeHand('Right', { x: 700, y: 300 }, 0.12),
    ]);
    t = runFrames(engine, t, 6, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.75),
      makeHand('Right', { x: 700, y: 300 }, 0.75),
    ]);

    const afterRelease = engine.getSnapshot();
    expect(afterRelease.previewString).toBeNull();
    expect(afterRelease.strings).toHaveLength(1);
    expect(afterRelease.strings[0].lengthPx).toBeCloseTo(400, 0);
    expect(afterRelease.logs.some((l) => l.kind === 'create')).toBe(true);
  });

  it('rejects 2D perspective false pinches when 3D world landmarks are apart and rejects clenched fists', () => {
    const engine = new GestureEngine();

    // 2D gap looks tiny (0.08) due to depth overlap, but 3D world gap is 0.65 (not touching)
    let t = runFrames(engine, 100, 10, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.08, { worldGapRatio: 0.65 }),
      makeHand('Right', { x: 700, y: 300 }, 0.08, { worldGapRatio: 0.65 }),
    ]);
    expect(engine.getSnapshot().previewString).toBeNull();
    expect(engine.getSnapshot().pinchStates.every((p) => !p.pinching)).toBe(true);

    // Clenched fists should also not trigger a pinch
    runFrames(engine, t, 10, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.1, { fist: true }),
      makeHand('Right', { x: 700, y: 300 }, 0.1, { fist: true }),
    ]);
    expect(engine.getSnapshot().previewString).toBeNull();
  });

  it('cancels accidental brief two-hand pinches released before hold/stretch intent', () => {
    const engine = new GestureEngine();
    let t = runFrames(engine, 100, 3, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.75),
      makeHand('Right', { x: 650, y: 300 }, 0.75),
    ]);
    // Briefly cross threshold just enough to enter pulling (~3 frames), then immediately open without moving
    t = runFrames(engine, t, 4, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.1),
      makeHand('Right', { x: 650, y: 300 }, 0.1),
    ]);
    t = runFrames(engine, t, 6, () => [
      makeHand('Left', { x: 300, y: 300 }, 0.8),
      makeHand('Right', { x: 650, y: 300 }, 0.8),
    ]);
    expect(engine.getSnapshot().strings).toHaveLength(0);
  });

  it('lets you pinch one side of a string to shorten it live, raises pitch, and allows live fretting + plucking', () => {
    const engine = new GestureEngine();
    engine.setScale('pentatonic');

    // Anchor a long horizontal string from x=200 to x=720 (520 px)
    engine.startPointerPull({ x: 200, y: 350 }, 100);
    engine.updatePointerPull({ x: 720, y: 350 }, 1280, 110);
    const created = engine.endPointerPull(120);
    expect(created).not.toBeNull();
    const initialMidi = created!.note.midi;
    expect(created!.lengthPx).toBeCloseTo(520, 0);

    // Left hand hovers near p1 (200, 350) -> hover indicator activates
    let t = runFrames(engine, 400, 3, () => [
      makeHand('Left', { x: 205, y: 350 }, 0.7),
      makeHand('Right', { x: 560, y: 260 }, 0.7),
    ]);
    expect(engine.getSnapshot().hoveredEndpoints).toHaveLength(1);
    expect(engine.getSnapshot().hoveredEndpoints[0].side).toBe('p1');

    // Left hand pinches p1 and drags inward to x=480 (shortening string from 520 px -> ~240 px)
    t = runFrames(engine, t, 6, () => [
      makeHand('Left', { x: 205, y: 350 }, 0.12),
      makeHand('Right', { x: 560, y: 260 }, 0.7),
    ]);
    expect(engine.getSnapshot().activeGrabs).toHaveLength(1);
    expect(engine.getSnapshot().activeGrabs[0].side).toBe('p1');

    t = runFrames(engine, t, 12, () => [
      makeHand('Left', { x: 480, y: 350 }, 0.12),
      makeHand('Right', { x: 590, y: 280 }, 0.7),
    ]);
    const shortened = engine.getSnapshot().strings[0];
    expect(shortened.lengthPx).toBeLessThan(260);
    expect(shortened.note.midi).toBeGreaterThan(initialMidi);

    // While Left hand STILL holds p1 shorter ("fretting"), Right hand flicks across the shortened string!
    const livePlucks = engine.update({
      timestampMs: t,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('Left', { x: 480, y: 350 }, 0.12),
        makeHand('Right', { x: 590, y: 420 }, 0.7),
      ],
      faceCount: 0,
    });
    expect(livePlucks).toHaveLength(1);
    expect(livePlucks[0].note.midi).toBe(shortened.note.midi);

    // Try pushing p1 right on top of p2 (720, 350) -> clamps cleanly to MIN_STRING_LENGTH_PX
    t = runFrames(engine, t + 33, 10, () => [
      makeHand('Left', { x: 710, y: 350 }, 0.12),
    ]);
    expect(engine.getSnapshot().strings[0].lengthPx).toBeGreaterThanOrEqual(
      ENGINE_CONFIG.MIN_STRING_LENGTH_PX - 1,
    );

    // Release pinch -> grab clears and string stays anchored at shortened length
    t = runFrames(engine, t, 6, () => [
      makeHand('Left', { x: 710, y: 350 }, 0.8),
    ]);
    expect(engine.getSnapshot().activeGrabs).toHaveLength(0);
    expect(engine.getSnapshot().strings).toHaveLength(1);
  });

  it('supports resizing an endpoint by dragging its pin in Mouse Demo mode', () => {
    const engine = new GestureEngine();
    engine.startPointerPull({ x: 200, y: 300 }, 10);
    engine.updatePointerPull({ x: 700, y: 300 }, 1280, 20);
    const str = engine.endPointerPull(30)!;
    const originalMidi = str.note.midi;

    // Click near p2 (700, 300) and drag inward to (400, 300)
    engine.startPointerPull({ x: 695, y: 302 }, 200);
    engine.updatePointerPull({ x: 400, y: 300 }, 1280, 220);
    engine.endPointerPull(240);

    expect(engine.getSnapshot().strings).toHaveLength(1);
    expect(engine.getSnapshot().strings[0].lengthPx).toBeCloseTo(200, 0);
    expect(engine.getSnapshot().strings[0].note.midi).toBeGreaterThan(originalMidi);
  });

  it('triggers a pluck when a fingertip crosses a string fast enough and respects cooldown', () => {
    const engine = new GestureEngine();

    engine.startPointerPull({ x: 250, y: 350 }, 100);
    engine.updatePointerPull({ x: 650, y: 350 }, 1280, 110);
    const str = engine.endPointerPull(120);
    expect(str).not.toBeNull();

    const t0 = 120 + ENGINE_CONFIG.POST_RELEASE_GRACE_MS + 50;
    engine.update({
      timestampMs: t0,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 300 }, 0.7)],
      faceCount: 0,
    });

    const plucks = engine.update({
      timestampMs: t0 + 30,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 400 }, 0.7)],
      faceCount: 0,
    });
    expect(plucks).toHaveLength(1);
    expect(plucks[0].speedPxPerSec).toBeGreaterThan(2000);
    expect(plucks[0].pluckT).toBeCloseTo(0.5, 2);
    expect(engine.getSnapshot().logs.some((l) => l.kind === 'pluck')).toBe(true);

    // Immediate upward swipe inside cooldown (< 95 ms) should NOT double-trigger
    const blocked = engine.update({
      timestampMs: t0 + 60,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 300 }, 0.7)],
      faceCount: 0,
    });
    expect(blocked).toHaveLength(0);

    // Swipe after cooldown expires should trigger again
    const secondPluck = engine.update({
      timestampMs: t0 + 160,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 400 }, 0.7)],
      faceCount: 0,
    });
    expect(secondPluck).toHaveLength(1);
  });

  it('supports undo and clear operations cleanly', () => {
    const engine = new GestureEngine();
    engine.startPointerPull({ x: 100, y: 200 }, 10);
    engine.updatePointerPull({ x: 400, y: 200 }, 1280, 15);
    engine.endPointerPull(20);

    engine.startPointerPull({ x: 100, y: 300 }, 30);
    engine.updatePointerPull({ x: 350, y: 300 }, 1280, 35);
    engine.endPointerPull(40);

    expect(engine.getSnapshot().strings).toHaveLength(2);
    engine.undoString();
    expect(engine.getSnapshot().strings).toHaveLength(1);
    engine.clearStrings();
    expect(engine.getSnapshot().strings).toHaveLength(0);
  });
});

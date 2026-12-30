import { describe, expect, it } from 'vitest';
import {
  ENGINE_CONFIG,
  GestureEngine,
  TrackedHand,
} from '../src/engine/gestureEngine';
import type { Point } from '../src/engine/geometry';

/** Helper that builds a synthetic 21-point hand with controlled pinch gap. */
function makeHand(
  id: string,
  indexTip: Point,
  pinchGapRatio: number,
  options?: {
    palmSize?: number;
    padPinch?: boolean;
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

  // Index DIP (7) and Fingertips (8, 12, 16, 20)
  landmarks[7] = { x: indexTip.x, y: indexTip.y + palmSize * 0.18 };
  landmarks[8] = { ...indexTip };

  if (options?.padPinch) {
    // Thumb touches index DIP pad while staying farther from the very tip
    landmarks[4] = {
      x: landmarks[7].x,
      y: landmarks[7].y + pinchGapRatio * palmSize,
    };
  } else {
    landmarks[4] = {
      x: landmarks[8].x,
      y: landmarks[8].y + pinchGapRatio * palmSize,
    };
  }

  landmarks[12] = { x: indexTip.x + 25, y: indexTip.y - 10 };
  landmarks[16] = { x: indexTip.x + 45, y: indexTip.y };
  landmarks[20] = { x: indexTip.x + 65, y: indexTip.y + 10 };

  const normalizedLandmarks = landmarks.map((p) => ({
    x: p.x / 1280,
    y: p.y / 720,
  }));

  return {
    id,
    handedness: id.includes('Right') ? 'Right' : 'Left',
    landmarks,
    normalizedLandmarks,
  };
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
  it('immediately shows a string when both hands pinch at ANY distance and dynamically changes length until release', () => {
    const engine = new GestureEngine();
    engine.setScale('chromatic');

    // Open hands enter very close together (only 12 px apart!)
    let t = runFrames(engine, 100, 2, () => [
      makeHand('hand-0', { x: 500, y: 300 }, 0.8),
      makeHand('hand-1', { x: 512, y: 300 }, 0.8),
    ]);
    expect(engine.getSnapshot().previewString).toBeNull();

    // Pinch both hands while still only 12 px apart -> string immediately appears!
    t = runFrames(engine, t, 4, () => [
      makeHand('hand-0', { x: 500, y: 300 }, 0.16),
      makeHand('hand-1', { x: 512, y: 300 }, 0.16),
    ]);
    expect(engine.getSnapshot().previewString).not.toBeNull();
    expect(engine.getSnapshot().previewString!.lengthPx).toBeLessThan(30);

    // While keeping both hands pinched, stretch them wide apart (500 px) -> length & note update live!
    t = runFrames(engine, t, 12, () => [
      makeHand('hand-0', { x: 250, y: 300 }, 0.22),
      makeHand('hand-1', { x: 750, y: 300 }, 0.22),
    ]);
    const stretched = engine.getSnapshot().previewString!;
    expect(stretched).not.toBeNull();
    expect(stretched.lengthPx).toBeGreaterThan(470);
    const lowMidi = stretched.note.midi;

    // Now move hands closer together while STILL pinched (even with medium gap 0.40 inside hysteresis band!)
    t = runFrames(engine, t, 12, () => [
      makeHand('hand-0', { x: 400, y: 300 }, 0.4),
      makeHand('hand-1', { x: 600, y: 300 }, 0.4),
    ]);
    const shortened = engine.getSnapshot().previewString!;
    expect(shortened).not.toBeNull();
    expect(shortened.lengthPx).toBeLessThan(230);
    expect(shortened.note.midi).toBeGreaterThan(lowMidi);

    // 1-frame MediaPipe hand drop should NOT prematurely anchor the string
    engine.update({
      timestampMs: t,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('hand-0', { x: 400, y: 300 }, 0.25)],
      faceCount: 0,
    });
    t += 33;
    expect(engine.getSnapshot().strings).toHaveLength(0);
    expect(engine.getSnapshot().previewString).not.toBeNull();

    // Release both hands -> anchors at the final ~200 px length!
    t = runFrames(engine, t, 6, () => [
      makeHand('hand-0', { x: 400, y: 300 }, 0.8),
      makeHand('hand-1', { x: 600, y: 300 }, 0.8),
    ]);
    const afterRelease = engine.getSnapshot();
    expect(afterRelease.previewString).toBeNull();
    expect(afterRelease.strings).toHaveLength(1);
    expect(afterRelease.strings[0].lengthPx).toBeCloseTo(200, -1);
  });

  it('detects pad-to-pad pinches (thumb touching index DIP pad) reliably', () => {
    const engine = new GestureEngine();
    let t = runFrames(engine, 100, 2, () => [
      makeHand('hand-0', { x: 300, y: 300 }, 0.8),
      makeHand('hand-1', { x: 650, y: 300 }, 0.8),
    ]);
    runFrames(engine, t, 5, () => [
      makeHand('hand-0', { x: 300, y: 300 }, 0.14, { padPinch: true }),
      makeHand('hand-1', { x: 650, y: 300 }, 0.14, { padPinch: true }),
    ]);
    expect(engine.getSnapshot().previewString).not.toBeNull();
    expect(engine.getSnapshot().pinchStates.every((p) => p.pinching)).toBe(true);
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
      makeHand('hand-0', { x: 204, y: 350 }, 0.75),
      makeHand('hand-1', { x: 560, y: 260 }, 0.75),
    ]);
    expect(engine.getSnapshot().hoveredEndpoints).toHaveLength(1);
    expect(engine.getSnapshot().hoveredEndpoints[0].side).toBe('p1');

    // Left hand pinches p1 and drags inward to x=480 (shortening string from 520 px -> ~240 px)
    t = runFrames(engine, t, 5, () => [
      makeHand('hand-0', { x: 204, y: 350 }, 0.14),
      makeHand('hand-1', { x: 560, y: 260 }, 0.75),
    ]);
    expect(engine.getSnapshot().activeGrabs).toHaveLength(1);
    expect(engine.getSnapshot().activeGrabs[0].side).toBe('p1');

    t = runFrames(engine, t, 12, () => [
      makeHand('hand-0', { x: 480, y: 350 }, 0.18),
      makeHand('hand-1', { x: 590, y: 280 }, 0.75),
    ]);
    const shortened = engine.getSnapshot().strings[0];
    expect(shortened.lengthPx).toBeLessThan(260);
    expect(shortened.note.midi).toBeGreaterThan(initialMidi);

    // While hand-0 STILL holds p1 shorter ("fretting"), hand-1 flicks across the shortened string!
    const livePlucks = engine.update({
      timestampMs: t,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('hand-0', { x: 480, y: 350 }, 0.18),
        makeHand('hand-1', { x: 590, y: 420 }, 0.75),
      ],
      faceCount: 0,
    });
    expect(livePlucks).toHaveLength(1);
    expect(livePlucks[0].note.midi).toBe(shortened.note.midi);

    // Pushing p1 right onto p2 clamps cleanly to MIN_STRING_LENGTH_PX
    t = runFrames(engine, t + 33, 10, () => [
      makeHand('hand-0', { x: 715, y: 350 }, 0.16),
    ]);
    expect(engine.getSnapshot().strings[0].lengthPx).toBeGreaterThanOrEqual(
      ENGINE_CONFIG.MIN_STRING_LENGTH_PX - 1,
    );

    // Release pinch -> grab clears and string stays anchored at shortened length
    t = runFrames(engine, t, 6, () => [
      makeHand('hand-0', { x: 715, y: 350 }, 0.8),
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
      hands: [makeHand('Right', { x: 450, y: 300 }, 0.75)],
      faceCount: 0,
    });

    const plucks = engine.update({
      timestampMs: t0 + 30,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 400 }, 0.75)],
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
      hands: [makeHand('Right', { x: 450, y: 300 }, 0.75)],
      faceCount: 0,
    });
    expect(blocked).toHaveLength(0);

    // Swipe after cooldown expires should trigger again
    const secondPluck = engine.update({
      timestampMs: t0 + 160,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 400 }, 0.75)],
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

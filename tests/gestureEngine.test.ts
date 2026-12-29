import { describe, expect, it } from 'vitest';
import {
  ENGINE_CONFIG,
  GestureEngine,
  TrackedHand,
} from '../src/engine/gestureEngine';
import type { Point } from '../src/engine/geometry';

/** Helper that builds a synthetic 21-point hand with controlled pinch gap and index tip position. */
function makeHand(
  id: 'Left' | 'Right',
  indexTip: Point,
  pinchGapRatio: number,
  palmSize = 100,
): TrackedHand {
  const landmarks: Point[] = Array.from({ length: 21 }, () => ({
    x: indexTip.x,
    y: indexTip.y + palmSize,
  }));
  // Wrist (0) and Middle MCP (9) define palmSize
  landmarks[0] = { x: indexTip.x, y: indexTip.y + palmSize * 1.5 };
  landmarks[9] = { x: indexTip.x, y: indexTip.y + palmSize * 0.5 };
  // Index tip (8) and Thumb tip (4) separated by pinchGapRatio * palmSize
  landmarks[8] = { ...indexTip };
  landmarks[4] = { x: indexTip.x, y: indexTip.y + pinchGapRatio * palmSize };
  // Keep other fingertips offset away from the index tip
  landmarks[12] = { x: indexTip.x + 25, y: indexTip.y + 80 };
  landmarks[16] = { x: indexTip.x + 45, y: indexTip.y + 90 };
  landmarks[20] = { x: indexTip.x + 65, y: indexTip.y + 100 };

  const normalizedLandmarks = landmarks.map((p) => ({
    x: p.x / 1280,
    y: p.y / 720,
  }));

  return { id, handedness: id, landmarks, normalizedLandmarks };
}

describe('GestureEngine', () => {
  it('pulls a preview string when both hands pinch and anchors it on release', () => {
    const engine = new GestureEngine();
    engine.setScale('chromatic');

    // Frame 1: both hands enter open (no pinch)
    engine.update({
      timestampMs: 100,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('Left', { x: 300, y: 300 }, 0.7),
        makeHand('Right', { x: 700, y: 300 }, 0.7),
      ],
      faceCount: 0,
    });
    expect(engine.getSnapshot().previewString).toBeNull();
    expect(engine.getSnapshot().strings).toHaveLength(0);

    // Frame 2: both hands pinch -> preview string appears
    engine.update({
      timestampMs: 133,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('Left', { x: 300, y: 300 }, 0.14),
        makeHand('Right', { x: 700, y: 300 }, 0.16),
      ],
      faceCount: 0,
    });
    const pulling = engine.getSnapshot();
    expect(pulling.previewString).not.toBeNull();
    expect(pulling.previewString!.lengthPx).toBeCloseTo(400, 0);
    expect(pulling.logs.some((l) => l.right === 'pull a string')).toBe(true);

    // Frame 3: hysteresis check (gap 0.28 is between PINCH_ON 0.24 and PINCH_OFF 0.32 -> still pinching)
    engine.update({
      timestampMs: 166,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('Left', { x: 300, y: 300 }, 0.28),
        makeHand('Right', { x: 700, y: 300 }, 0.28),
      ],
      faceCount: 0,
    });
    expect(engine.getSnapshot().previewString).not.toBeNull();
    expect(engine.getSnapshot().strings).toHaveLength(0);

    // Frame 4: hands open past PINCH_OFF -> string commits!
    engine.update({
      timestampMs: 200,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [
        makeHand('Left', { x: 300, y: 300 }, 0.55),
        makeHand('Right', { x: 700, y: 300 }, 0.55),
      ],
      faceCount: 0,
    });
    const afterRelease = engine.getSnapshot();
    expect(afterRelease.previewString).toBeNull();
    expect(afterRelease.strings).toHaveLength(1);
    expect(afterRelease.strings[0].lengthPx).toBeCloseTo(400, 0);
    expect(afterRelease.logs.some((l) => l.kind === 'create')).toBe(true);
  });

  it('triggers a pluck when a fingertip crosses a string fast enough and respects cooldown', () => {
    const engine = new GestureEngine();

    // Anchor a horizontal string at y = 350 from x = 250 to x = 650
    engine.startPointerPull({ x: 250, y: 350 }, 100);
    engine.updatePointerPull({ x: 650, y: 350 }, 1280);
    const str = engine.endPointerPull(100);
    expect(str).not.toBeNull();

    // Move hand above the string after post-release grace period
    const t0 = 100 + ENGINE_CONFIG.POST_RELEASE_GRACE_MS + 50;
    engine.update({
      timestampMs: t0,
      viewportWidth: 1280,
      viewportHeight: 720,
      hands: [makeHand('Right', { x: 450, y: 300 }, 0.7)],
      faceCount: 0,
    });

    // Fast downward flick across y = 350 in 30 ms (~3333 px/s)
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
    engine.updatePointerPull({ x: 400, y: 200 }, 1280);
    engine.endPointerPull(10);

    engine.startPointerPull({ x: 100, y: 300 }, 20);
    engine.updatePointerPull({ x: 350, y: 300 }, 1280);
    engine.endPointerPull(20);

    expect(engine.getSnapshot().strings).toHaveLength(2);
    engine.undoString();
    expect(engine.getSnapshot().strings).toHaveLength(1);
    engine.clearStrings();
    expect(engine.getSnapshot().strings).toHaveLength(0);
  });
});

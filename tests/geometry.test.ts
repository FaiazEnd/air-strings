import { describe, expect, it } from 'vitest';
import { distance, midpoint, segmentsIntersect } from '../src/engine/geometry';

describe('geometry', () => {
  it('computes Euclidean distance and midpoint', () => {
    expect(distance({ x: 0, y: 0 }, { x: 3, y: 4 })).toBe(5);
    expect(midpoint({ x: 10, y: 20 }, { x: 30, y: 40 })).toEqual({ x: 20, y: 30 });
  });

  it('detects clean perpendicular intersection with exact tB pluck position', () => {
    // Horizontal string from (100, 200) to (500, 200); finger crosses at x=200 (tB = 0.25)
    const res = segmentsIntersect(
      { x: 200, y: 150 },
      { x: 200, y: 250 },
      { x: 100, y: 200 },
      { x: 500, y: 200 },
    );
    expect(res).not.toBeNull();
    expect(res!.hit).toBe(true);
    expect(res!.tB).toBeCloseTo(0.25, 5);
    expect(res!.point.x).toBeCloseTo(200, 5);
    expect(res!.point.y).toBeCloseTo(200, 5);
  });

  it('returns opposite crossing directions for downward vs upward swipes', () => {
    const down = segmentsIntersect(
      { x: 250, y: 150 },
      { x: 250, y: 250 },
      { x: 100, y: 200 },
      { x: 400, y: 200 },
    );
    const up = segmentsIntersect(
      { x: 250, y: 250 },
      { x: 250, y: 150 },
      { x: 100, y: 200 },
      { x: 400, y: 200 },
    );
    expect(down).not.toBeNull();
    expect(up).not.toBeNull();
    expect(down!.direction).toBe(-up!.direction);
  });

  it('returns null for parallel or non-intersecting segments', () => {
    // Parallel
    expect(
      segmentsIntersect(
        { x: 0, y: 0 },
        { x: 100, y: 0 },
        { x: 0, y: 10 },
        { x: 100, y: 10 },
      ),
    ).toBeNull();

    // Non-intersecting (falls short)
    expect(
      segmentsIntersect(
        { x: 200, y: 100 },
        { x: 200, y: 180 },
        { x: 100, y: 200 },
        { x: 300, y: 200 },
      ),
    ).toBeNull();
  });
});

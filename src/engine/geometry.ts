export interface Point {
  x: number;
  y: number;
}

export interface IntersectionResult {
  hit: true;
  /** Parametric position [0, 1] along segment A (finger path). */
  tA: number;
  /** Parametric position [0, 1] along segment B (string). */
  tB: number;
  /** Exact intersection coordinates. */
  point: Point;
  /** Sign of the crossing direction (+1 or -1) relative to segment B's normal. */
  direction: 1 | -1;
}

export function distance(a: Point, b: Point): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

export function midpoint(a: Point, b: Point): Point {
  return {
    x: (a.x + b.x) * 0.5,
    y: (a.y + b.y) * 0.5,
  };
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function cross(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx;
}

/**
 * Computes the exact 2D intersection between segment A (a1 -> a2) and segment B (b1 -> b2).
 * Returns null if the segments are parallel, collinear, or do not intersect.
 */
export function segmentsIntersect(
  a1: Point,
  a2: Point,
  b1: Point,
  b2: Point,
): IntersectionResult | null {
  const rx = a2.x - a1.x;
  const ry = a2.y - a1.y;
  const sx = b2.x - b1.x;
  const sy = b2.y - b1.y;

  const denom = cross(rx, ry, sx, sy);
  if (Math.abs(denom) < 1e-8) {
    return null;
  }

  const qpx = b1.x - a1.x;
  const qpy = b1.y - a1.y;

  const tA = cross(qpx, qpy, sx, sy) / denom;
  const tB = cross(qpx, qpy, rx, ry) / denom;

  if (tA >= 0 && tA <= 1 && tB >= 0 && tB <= 1) {
    return {
      hit: true,
      tA,
      tB,
      point: {
        x: b1.x + tB * sx,
        y: b1.y + tB * sy,
      },
      direction: denom > 0 ? 1 : -1,
    };
  }

  return null;
}

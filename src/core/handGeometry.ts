import type { Vec2, Vec3 } from '../types/hand';

export interface HandPose {
  pinching: boolean;
  pinchStrength: number;
  openness: number;
  /** Thumb, index, middle, ring, pinky; 1 is curled. */
  curls: [number, number, number, number, number];
  palmOutline: Vec3[];
  palmCenter: Vec2;
  palmArea: number;
  palmLongAxis: Vec2;
  width: number;
  aspect: number;
  handedness: 'Left' | 'Right';
}

type Point = { x: number; y: number };

export const PALM_FLEX_RANGE = 0.16;
export const GAUGE_WIDTH = 0.71;
export const APPROACH_RATIO = 1.06;

export function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

export function norm(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function center(pts: Vec3[]): Vec2 {
  return { x: pts.reduce((s, p) => s + p.x, 0) / pts.length, y: pts.reduce((s, p) => s + p.y, 0) / pts.length };
}

function signedArea(pts: Point[]): number {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    area += p.x * q.y - q.x * p.y;
  }
  return area / 2;
}

function catmull(a: Point, b: Point, c: Point, d: Point, t: number): Point {
  const t2 = t * t;
  const t3 = t2 * t;
  return {
    x: 0.5 * (2 * b.x + (c.x - a.x) * t + (2 * a.x - 5 * b.x + 4 * c.x - d.x) * t2 + (-a.x + 3 * b.x - 3 * c.x + d.x) * t3),
    y: 0.5 * (2 * b.y + (c.y - a.y) * t + (2 * a.y - 5 * b.y + 4 * c.y - d.y) * t2 + (-a.y + 3 * b.y - 3 * c.y + d.y) * t3),
  };
}

export function analyzeHand(lm: Vec3[]): HandPose {
  const wrist = lm[0];
  const index = lm[5];
  const middle = lm[9];
  const ring = lm[13];
  const pinky = lm[17];
  const across = { x: pinky.x - index.x, y: pinky.y - index.y };
  const length = Math.max(0.035, norm(wrist, middle));
  // Thumb side in image coordinates distinguishes the palm from its mirror image.
  const cross = across.x * (lm[1].y - index.y) - across.y * (lm[1].x - index.x);
  const handedness: 'Left' | 'Right' = cross >= 0 ? 'Left' : 'Right';
  const minor = (norm(index, pinky) + norm(index, ring) + norm(middle, pinky) + 2 * norm(middle, ring)) / 5;
  const axis = { x: (middle.x - wrist.x) / length, y: (middle.y - wrist.y) / length };
  const pad = norm(lm[4], lm[8]);
  const tips = [8, 12, 16, 20];
  const openness = clamp((tips.reduce((s, i) => s + norm(lm[i], wrist) / length, 0) / 4 - 1.08) / 1.07, 0, 1);
  const curls = ([4, 5, 9, 13, 17] as const).map((i, finger) => {
    const chain = [lm[i], lm[i + 1], lm[i + 2], lm[i + 3]];
    const base = i === 4 ? lm[1] : lm[i];
    const bias = [0.045, 0.065, -0.035, 0.095, 0.165][finger] * length;
    return clamp((norm(chain[3], base) + bias - norm(chain[0], chain[3])) / length / 0.58, 0, 1);
  }) as HandPose['curls'];
  const fist = curls[1] > 0.74 && curls[2] > 0.72 && curls[3] > 0.70 && curls[4] > 0.66;
  const pinching = pad / length < 0.52 * APPROACH_RATIO && curls[1] > 0.14 && !fist;
  return {
    pinching,
    pinchStrength: clamp(1 - (pad / length - 0.12) / 0.88, 0, 1),
    openness,
    curls,
    palmOutline: palmOutline(lm),
    palmCenter: center([lm[0], lm[1], lm[5], lm[9], lm[13], lm[17]]),
    palmArea: Math.abs(signedArea(palmOutline(lm))),
    palmLongAxis: axis,
    width: minor,
    aspect: clamp(minor / length, 0, 2),
    handedness,
  };
}

export function palmOutline(lm: Vec3[]): Vec3[] {
  const anchor = [0, 1, 5, 9, 13, 17].map(i => lm[i]);
  const outline: Vec3[] = [];
  const steps = 5;
  for (let i = 0; i < anchor.length; i++) {
    const a = anchor[(i - 1 + anchor.length) % anchor.length];
    const b = anchor[i];
    const c = anchor[(i + 1) % anchor.length];
    const d = anchor[(i + 2) % anchor.length];
    for (let j = 0; j < steps; j++) {
      const p = catmull(a, b, c, d, j / steps);
      outline.push({ x: p.x, y: p.y, z: b.z });
    }
  }
  return outline;
}

/** Tip-anchored screen plane ray; z is not treated as calibrated depth. */
export function pointingRay(lm: Vec3[], index = false): Vec2 {
  const a = lm[index ? 5 : 0];
  const b = lm[index ? 8 : 9];
  const len = Math.max(1e-6, Math.hypot(b.x - a.x, b.y - a.y));
  return { x: (b.x - a.x) / len, y: (b.y - a.y) / len };
}

import type { Vec3 } from '../types/hand';

interface Pt {
  x: number;
  y: number;
}

interface FingerDef {
  joints: [number, number, number, number];
  /** Full finger radius per joint, in hand-length units (measured from a real open palm). */
  radii: [number, number, number, number];
}

// Anatomical finger chains matching the 21-landmark layout.
const FINGER_DEFS: FingerDef[] = [
  { joints: [1, 2, 3, 4], radii: [0.06, 0.056, 0.051, 0.046] }, // thumb
  { joints: [5, 6, 7, 8], radii: [0.052, 0.046, 0.042, 0.037] }, // index
  { joints: [9, 10, 11, 12], radii: [0.054, 0.048, 0.043, 0.038] }, // middle
  { joints: [13, 14, 15, 16], radii: [0.05, 0.045, 0.04, 0.035] }, // ring
  { joints: [17, 18, 19, 20], radii: [0.044, 0.039, 0.034, 0.03] }, // pinky
];

// Wrist half width and wrist->middle-MCP distance in hand-length units.
const WRIST_HALF_WIDTH = 0.135;
const PALM_LENGTH = 0.535;

// A finger bent beyond this angle (radians) reads as folded in a 2D silhouette.
const FOLD_LIMIT = 1.05;

function sub(a: Pt, b: Pt): Pt {
  return { x: a.x - b.x, y: a.y - b.y };
}
function add(a: Pt, b: Pt): Pt {
  return { x: a.x + b.x, y: a.y + b.y };
}
function mul(a: Pt, s: number): Pt {
  return { x: a.x * s, y: a.y * s };
}
function dot(a: Pt, b: Pt): number {
  return a.x * b.x + a.y * b.y;
}
function length(a: Pt): number {
  return Math.hypot(a.x, a.y);
}
function norm(a: Pt): Pt {
  const l = length(a);
  return l > 1e-6 ? { x: a.x / l, y: a.y / l } : { x: 0, y: -1 };
}
function mid(a: Pt, b: Pt): Pt {
  return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
}
function wrapPi(a: number): number {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

interface EvaluatedChain {
  q: Pt[];
  /** Offset points on the thumb side of the finger. */
  sideA: Pt[];
  /** Offset points on the pinky side of the finger. */
  sideB: Pt[];
  radii: number[];
  /** Direction of the rounded cap at the last visible joint. */
  capTangent: Pt;
}

/** How many joints of a finger stay visible in the silhouette (2..4). */
function visibleJointCount(q: Pt[]): number {
  const bend = (a: Pt, b: Pt, c: Pt): number => {
    const v1 = norm(sub(a, b));
    const v2 = norm(sub(c, b));
    const straight = Math.acos(Math.max(-1, Math.min(1, dot(v1, v2)))); // PI when straight
    return Math.PI - straight;
  };
  if (bend(q[0], q[1], q[2]) > FOLD_LIMIT) return 2;
  if (bend(q[1], q[2], q[3]) > FOLD_LIMIT) return 3;
  return 4;
}

function evaluateChain(P: Pt[], def: FingerDef, scale: number, thumbSide: Pt): EvaluatedChain {
  const all = def.joints.map((j) => P[j]);
  const n = visibleJointCount(all);
  const q = all.slice(0, n);
  const tangents: Pt[] = [];
  for (let i = 0; i < n; i++) {
    if (i === 0) tangents.push(norm(sub(q[1], q[0])));
    else if (i === n - 1) tangents.push(norm(sub(q[n - 1], q[n - 2])));
    else tangents.push(norm(add(norm(sub(q[i + 1], q[i])), norm(sub(q[i], q[i - 1])))));
  }
  const radii = def.radii.slice(0, n).map((r) => r * scale);
  // Decide the thumb-side orientation once at the finger base, then keep it continuous.
  const n0 = { x: tangents[0].y, y: -tangents[0].x };
  const flip = dot(n0, thumbSide) < 0 ? -1 : 1;
  const sideA: Pt[] = [];
  const sideB: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const nrm = { x: tangents[i].y * flip, y: -tangents[i].x * flip };
    sideA.push({ x: q[i].x + nrm.x * radii[i], y: q[i].y + nrm.y * radii[i] });
    sideB.push({ x: q[i].x - nrm.x * radii[i], y: q[i].y - nrm.y * radii[i] });
  }
  return { q, sideA, sideB, radii, capTangent: tangents[n - 1] };
}

/** Builds an ordered polyline approximating a closed silhouette of the hand. */
class OutlineBuilder {
  pts: Pt[] = [];

  moveTo(p: Pt): void {
    this.pts = [p];
  }

  lineTo(p: Pt): void {
    this.pts.push(p);
  }

  /** Quadratic Bezier from the current point to `p` with control point `c`. */
  quadTo(c: Pt, p: Pt, steps = 8): void {
    const a = this.pts[this.pts.length - 1];
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const u = 1 - t;
      this.pts.push({
        x: u * u * a.x + 2 * u * t * c.x + t * t * p.x,
        y: u * u * a.y + 2 * u * t * c.y + t * t * p.y,
      });
    }
  }

  /** Circular arc starting at angle `a0` and sweeping by `delta` radians. */
  arc(center: Pt, r: number, a0: number, delta: number, steps = 16): void {
    for (let i = 1; i <= steps; i++) {
      const ang = a0 + delta * (i / steps);
      this.pts.push({ x: center.x + Math.cos(ang) * r, y: center.y + Math.sin(ang) * r });
    }
  }
}

/** Smooth spline through `pts` starting from the builder's current point. */
function smoothThrough(builder: OutlineBuilder, pts: Pt[]): void {
  if (pts.length < 2) return;
  if (pts.length === 2) {
    builder.lineTo(pts[1]);
    return;
  }
  builder.lineTo(mid(pts[0], pts[1]));
  for (let i = 1; i < pts.length - 1; i++) {
    builder.quadTo(pts[i], mid(pts[i], pts[i + 1]));
  }
  builder.lineTo(pts[pts.length - 1]);
}

/** Rounded cap at the last visible joint (fingertip or a folded knuckle). */
function addCapArc(builder: OutlineBuilder, chain: EvaluatedChain): void {
  const last = chain.q.length - 1;
  const center = chain.q[last];
  const r = chain.radii[last];
  const a = chain.sideA[last];
  const b = chain.sideB[last];
  const aStart = Math.atan2(a.y - center.y, a.x - center.x);
  const aEnd = Math.atan2(b.y - center.y, b.x - center.x);
  const aTip = Math.atan2(chain.capTangent.y, chain.capTangent.x);
  const delta = wrapPi(aTip - aStart) + wrapPi(aEnd - aTip);
  builder.arc(center, r, aStart, delta);
}

export interface HandOutlineResult {
  points: Pt[];
  joints: Pt[];
  /** Palm length in pixels (wrist -> middle MCP), used for styling scale. */
  scale: number;
}

/** Computes the closed silhouette polyline of a hand from its 21 landmarks. */
export function buildHandOutline(lm: Vec3[], width: number, height: number): HandOutlineResult | null {
  if (lm.length < 21) return null;
  const P: Pt[] = lm.map((p) => ({ x: p.x * width, y: p.y * height }));

  const wristToMid = length(sub(P[9], P[0]));
  if (wristToMid < 1) return null;
  const scale = wristToMid / PALM_LENGTH;

  const axis = norm(sub(P[9], P[0]));
  // Thumb side = perpendicular component of (index MCP - wrist) relative to the palm axis.
  const towardIndex = sub(P[5], P[0]);
  let thumbSide = sub(towardIndex, mul(axis, dot(towardIndex, axis)));
  if (length(thumbSide) < 1e-3) thumbSide = { x: axis.y, y: -axis.x };
  thumbSide = norm(thumbSide);

  const chains = FINGER_DEFS.map((def) => evaluateChain(P, def, scale, thumbSide));
  const thumb = chains[0];
  const b = new OutlineBuilder();

  // --- Wrist + thenar (thumb-side edge of the palm) ---
  const wl = add(P[0], mul(thumbSide, WRIST_HALF_WIDTH * scale));
  const wr = add(P[0], mul(thumbSide, -WRIST_HALF_WIDTH * scale));
  b.moveTo(wl);

  // Thenar bulge: wrist -> thumb MCP (outer side), guided by the thumb CMC offset.
  const thenarCtrl = add(thumb.sideA[0], mul(thumbSide, 0.012 * scale));

  // --- Thumb: outer edge -> cap -> inner edge ---
  if (thumb.sideA.length > 2) {
    const join = mid(thumb.sideA[1], thumb.sideA[2]);
    b.quadTo(thenarCtrl, join, 10);
    smoothThrough(b, [join, ...thumb.sideA.slice(1)]);
  } else {
    b.quadTo(thenarCtrl, thumb.sideA[1], 10);
  }
  addCapArc(b, thumb);
  smoothThrough(b, thumb.sideB.slice(1).reverse());

  // --- Thumb web (concave notch between thumb and index) ---
  const index = chains[1];
  const webCtrl = add(add(mul(P[1], 0.38), mul(P[2], 0.24)), mul(P[5], 0.38));
  b.quadTo(webCtrl, index.sideA[0], 12);

  // --- Four fingers: up the thumb side, around the cap, back down the pinky side ---
  for (let f = 1; f <= 4; f++) {
    const chain = chains[f];
    if (f > 1) {
      // Scalloped web notch between adjacent fingers, dipping slightly toward the wrist.
      const from = chains[f - 1].sideB[0];
      const to = chain.sideA[0];
      const ctrl = add(mid(from, to), mul(axis, -0.026 * scale));
      b.quadTo(ctrl, to, 8);
    }
    smoothThrough(b, chain.sideA);
    addCapArc(b, chain);
    smoothThrough(b, chain.sideB.slice().reverse());
  }

  // --- Hypothenar (pinky-side palm edge) -> wrist ---
  const pinky = chains[4];
  const hypoMid = mid(pinky.sideB[0], wr);
  const hypoCtrl = add(hypoMid, mul(thumbSide, -0.024 * scale));
  b.quadTo(hypoCtrl, wr, 10);

  // --- Wrist base closing the loop ---
  const wristCtrl = add(P[0], mul(axis, -0.024 * scale));
  b.quadTo(wristCtrl, wl, 8);

  return { points: b.pts, joints: P, scale };
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean.length === 3 ? clean.replace(/./g, (c) => c + c) : clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const TIP_INDICES = new Set([4, 8, 12, 16, 20]);

function pointInPolygon(poly: Pt[], p: Pt): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
  }
  return inside;
}

export interface DrawOutlineOptions {
  /** Faint inner body fill (used when the outline stands alone, not over the solid 3D pass). */
  fill?: boolean;
  /** Joint landmark markers on top of the outline. */
  joints?: boolean;
  /** Layered outer glow strokes (off when the WebGL solid pass already provides rim + halo). */
  glow?: boolean;
  /** Opacity multiplier for the silhouette strokes (1 = full strength). */
  opacity?: number;
  /** Opacity for the joint marker dots (defaults to `opacity`). */
  jointOpacity?: number;
}

/** Draws a glowing outline of the hand silhouette onto a 2D canvas. */
export function drawHandOutline(
  ctx: CanvasRenderingContext2D,
  lm: Vec3[],
  width: number,
  height: number,
  accent: string,
  opts: DrawOutlineOptions = {}
): void {
  const {
    fill = true,
    joints: drawJoints = true,
    glow = true,
    opacity = 1,
    jointOpacity = opacity,
  } = opts;
  const outline = buildHandOutline(lm, width, height);
  if (!outline) return;
  const { points, joints, scale } = outline;
  if (points.length < 4) return;
  const [r, g, b] = hexToRgb(accent);
  const rgba = (a: number): string => `rgba(${r}, ${g}, ${b}, ${a})`;

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  const trace = (): void => {
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) {
      ctx.lineTo(points[i].x, points[i].y);
    }
    ctx.closePath();
  };

  // Faint inner body so the silhouette reads as a solid hand, not just a wire
  if (fill) {
    trace();
    ctx.fillStyle = rgba(0.045 * opacity);
    ctx.fill();
  }

  // Layered glow: wide soft halo -> mid glow -> crisp core line
  if (glow) {
    trace();
    ctx.strokeStyle = rgba(0.1 * opacity);
    ctx.lineWidth = Math.max(10, scale * 0.06);
    ctx.stroke();

    trace();
    ctx.strokeStyle = rgba(0.26 * opacity);
    ctx.lineWidth = Math.max(4.5, scale * 0.024);
    ctx.stroke();
  } else {
    // Thin soft backing keeps the crisp line anti-aliased against the 3D surface
    trace();
    ctx.strokeStyle = rgba(0.22 * opacity);
    ctx.lineWidth = Math.max(3, scale * 0.014);
    ctx.stroke();
  }

  trace();
  ctx.strokeStyle = rgba(0.96 * opacity);
  ctx.lineWidth = glow ? Math.max(1.6, scale * 0.01) : Math.max(1.3, scale * 0.008);
  ctx.stroke();

  // Joint markers (fingertips slightly larger); folded landmarks outside the silhouette are skipped
  if (drawJoints) {
    for (let i = 0; i < joints.length; i++) {
      const p = joints[i];
      if (!pointInPolygon(points, p)) continue;
      const rad = Math.max(1.6, scale * (TIP_INDICES.has(i) ? 0.014 : 0.008));
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
      ctx.fillStyle = rgba(0.95 * jointOpacity);
      ctx.fill();
    }
  }

  ctx.restore();
}

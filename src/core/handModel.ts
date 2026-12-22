import type { Vec3 } from '../types/hand';

/**
 * Anatomically proportioned canonical hand (hand length = 1.0, wrist crease at origin,
 * fingers pointing +Y, thumb on -X, palm side facing +Z) modelled as a smooth signed
 * distance field and sampled into a dense surface point cloud.
 *
 * Every point is bound to two bones (linear blend skinning). Per frame the 16 bone
 * transforms are solved from the 21 MediaPipe landmarks and pushed to the GPU, so the
 * point cloud behaves like a real skinned 3D hand mesh: articulated fingers, knuckles,
 * thenar / hypothenar volume, rounded wrist and true 3D depth.
 */

export const HAND_BONE_COUNT = 16;
const TARGET_POINTS = 46000;

type V3 = readonly [number, number, number];

/** MediaPipe landmark ordering. Anthropometric proportions relative to hand length.
 *  Measured from a straight adult open palm (fingers slightly spread, thumb ~40°):
 *  palm span at knuckles 0.42, wrist 0.28, finger spacing ~0.115, the finger axis sits
 *  ~0.02 ulnar of the wrist centre, phalanx ratio ≈ 0.50 / 0.30 / 0.20. */
export const CANONICAL_JOINTS: readonly V3[] = [
  [0.0, 0.0, 0.0], // 0 wrist
  [-0.108, 0.1, 0.02], // 1 thumb CMC
  [-0.242, 0.248, 0.024], // 2 thumb MCP
  [-0.335, 0.345, 0.018], // 3 thumb IP
  [-0.47, 0.445, 0.012], // 4 thumb tip
  [-0.115, 0.525, 0.0], // 5 index MCP
  [-0.124, 0.74, 0.0], // 6 index PIP
  [-0.132, 0.86, 0.0], // 7 index DIP
  [-0.138, 0.942, 0.0], // 8 index tip
  [0.002, 0.54, 0.0], // 9 middle MCP
  [0.001, 0.765, 0.0], // 10 middle PIP
  [0.0, 0.902, 0.0], // 11 middle DIP
  [0.0, 1.0, 0.0], // 12 middle tip
  [0.105, 0.515, 0.0], // 13 ring MCP
  [0.12, 0.728, 0.0], // 14 ring PIP
  [0.132, 0.86, 0.0], // 15 ring DIP
  [0.142, 0.952, 0.0], // 16 ring tip
  [0.225, 0.49, 0.0], // 17 pinky MCP
  [0.245, 0.65, 0.0], // 18 pinky PIP
  [0.256, 0.742, 0.0], // 19 pinky DIP
  [0.266, 0.815, 0.0], // 20 pinky tip
];

interface ChainDef {
  joints: [number, number, number, number];
  bones: [number, number, number];
  radii: [number, number, number, number];
}

// Joint radii (full radius in hand-length units), measured from a real open palm:
// fingers are nearly cylindrical with a gentle 10–15% taper (NOT beaded).
const CHAIN_DEFS: ChainDef[] = [
  // thumb
  { joints: [1, 2, 3, 4], bones: [1, 2, 3], radii: [0.056, 0.054, 0.051, 0.045] },
  // index
  { joints: [5, 6, 7, 8], bones: [4, 5, 6], radii: [0.052, 0.049, 0.046, 0.043] },
  // middle
  { joints: [9, 10, 11, 12], bones: [7, 8, 9], radii: [0.051, 0.05, 0.048, 0.045] },
  // ring
  { joints: [13, 14, 15, 16], bones: [10, 11, 12], radii: [0.046, 0.044, 0.042, 0.039] },
  // pinky
  { joints: [17, 18, 19, 20], bones: [13, 14, 15], radii: [0.04, 0.037, 0.034, 0.031] },
];

// ---------------------------------------------------------------------------
// SDF primitives (scalar, allocation-free hot path)
// ---------------------------------------------------------------------------

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

function sdRoundCone(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  r1: number,
  r2: number
): number {
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const l2 = bax * bax + bay * bay + baz * baz;
  const rr = r1 - r2;
  const a2 = l2 - rr * rr;
  const il2 = 1 / l2;
  const pax = px - ax;
  const pay = py - ay;
  const paz = pz - az;
  const y = pax * bax + pay * bay + paz * baz;
  const z = y - l2;
  const xvx = pax * l2 - bax * y;
  const xvy = pay * l2 - bay * y;
  const xvz = paz * l2 - baz * y;
  const x2 = xvx * xvx + xvy * xvy + xvz * xvz;
  const y2 = y * y * l2;
  const z2 = z * z * l2;
  const k = Math.sign(rr) * rr * rr * x2;
  if (Math.sign(z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - r2;
  if (Math.sign(y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - r1;
  return (Math.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1;
}

interface ConePrim {
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  r1: number;
  r2: number;
}

interface FingerPrims {
  cones: ConePrim[];
  jointSpheres: Array<{ x: number; y: number; z: number; r: number }>;
}

const FINGER_PRIMS: FingerPrims[] = CHAIN_DEFS.map((def) => {
  const cones: ConePrim[] = [];
  const jointSpheres: Array<{ x: number; y: number; z: number; r: number }> = [];
  for (let k = 0; k < 3; k++) {
    const a = CANONICAL_JOINTS[def.joints[k]];
    const b = CANONICAL_JOINTS[def.joints[k + 1]];
    // Natural finger: almost cylindrical shaft, only a faint swelling over each joint
    cones.push({
      ax: a[0],
      ay: a[1],
      az: a[2],
      bx: b[0],
      by: b[1],
      bz: b[2],
      r1: def.radii[k] * 0.96,
      r2: def.radii[k + 1] * 0.96,
    });
  }
  for (let k = 0; k < 4; k++) {
    const j = CANONICAL_JOINTS[def.joints[k]];
    // Knuckles sit proud on the dorsal (back-of-hand, -Z) side; fingertips round off
    const dorsal = k === 0 ? -0.008 : k === 1 ? -0.004 : k === 2 ? -0.003 : -0.002;
    const bulge = k === 3 ? 0.98 : 1.025;
    jointSpheres.push({
      x: j[0],
      y: j[1] + (k === 3 ? -0.003 : 0),
      z: j[2] + dorsal,
      r: def.radii[k] * bulge,
    });
  }
  return { cones, jointSpheres };
});

// Metacarpal fan: four tapering bones radiating from the carpus to the knuckle arch,
// matching the measured open-palm layout (widest at the knuckles, ulnar-biased).
interface MetaCone extends ConePrim {
  fingerprint: number;
}
const META_CONES: MetaCone[] = [
  { fingerprint: 0, ax: -0.02, ay: 0.125, az: 0.004, bx: -0.115, by: 0.525, bz: 0.0, r1: 0.058, r2: 0.05 },
  { fingerprint: 1, ax: 0.012, ay: 0.13, az: 0.008, bx: 0.002, by: 0.54, bz: 0.0, r1: 0.06, r2: 0.05 },
  { fingerprint: 2, ax: 0.045, ay: 0.125, az: 0.004, bx: 0.102, by: 0.515, bz: 0.0, r1: 0.056, r2: 0.047 },
  { fingerprint: 3, ax: 0.075, ay: 0.115, az: 0.0, bx: 0.208, by: 0.475, bz: 0.0, r1: 0.05, r2: 0.045 },
];

// Thenar / hypothenar muscle pads (kept inside the palm so the thumb web stays open)
const THENAR: ConePrim = { ax: -0.05, ay: 0.11, az: 0.022, bx: -0.19, by: 0.215, bz: 0.016, r1: 0.078, r2: 0.055 };
const HYPOTHENAR: ConePrim = { ax: 0.115, ay: 0.12, az: 0.018, bx: 0.19, by: 0.365, bz: 0.012, r1: 0.062, r2: 0.055 };

/**
 * Plan-view capsule: a round cone evaluated in an XY plan with its Z axis squashed by
 * `squash`. The zero set is a flat, rounded plate (palm) or an elliptic pad (muscle),
 * which is what gives the hand a broad palm silhouette instead of a cylindrical blob.
 */
function sdPlanCone(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  r1: number,
  r2: number,
  squash: number
): number {
  return sdRoundCone(px, py, pz * squash, ax, ay, 0, bx, by, 0, r1, r2) / squash;
}

function fingerSDF(f: number, x: number, y: number, z: number): number {
  const prims = FINGER_PRIMS[f];
  let d = 1e9;
  for (let i = 0; i < 3; i++) {
    const c = prims.cones[i];
    d = smin(d, sdRoundCone(x, y, z, c.ax, c.ay, c.az, c.bx, c.by, c.bz, c.r1, c.r2), 0.01);
  }
  for (let i = 0; i < 4; i++) {
    const s = prims.jointSpheres[i];
    const dist = Math.hypot(x - s.x, y - s.y, z - s.z) - s.r;
    d = smin(d, dist, 0.011);
  }
  return d;
}

function handSDF(x: number, y: number, z: number): number {
  // Palm plate: wrist (0.277 wide) flaring into the measured mid-palm, ulnar-biased
  let palmD = sdPlanCone(x, y, z, 0.004, -0.02, 0.004, 0.13, 0.138, 0.14, 1.5);
  palmD = smin(
    palmD,
    sdPlanCone(x, y, z, 0.016, 0.12, 0.02, 0.42, 0.162, 0.18, 2.3),
    0.028
  );
  // Knuckle arch via metacarpal fan
  for (let i = 0; i < META_CONES.length; i++) {
    const m = META_CONES[i];
    const d = sdRoundCone(x, y, z * 1.7, m.ax, m.ay, m.az, m.bx, m.by, m.bz, m.r1, m.r2) / 1.7;
    palmD = smin(palmD, d, 0.026);
  }
  // Fleshy muscle pads
  palmD = smin(
    palmD,
    sdPlanCone(x, y, z, THENAR.ax, THENAR.ay, THENAR.bx, THENAR.by, THENAR.r1, THENAR.r2, 1.5),
    0.03
  );
  palmD = smin(
    palmD,
    sdPlanCone(x, y, z, HYPOTHENAR.ax, HYPOTHENAR.ay, HYPOTHENAR.bx, HYPOTHENAR.by, HYPOTHENAR.r1, HYPOTHENAR.r2, 1.55),
    0.03
  );

  // Each finger blends into the palm individually (concave thumb web, scalloped finger webs)
  let best = 1e9;
  for (let f = 0; f < 5; f++) {
    const fd = fingerSDF(f, x, y, z);
    const blend = smin(palmD, fd, f === 0 ? 0.01 : 0.018);
    if (blend < best) best = blend;
  }
  return best;
}

// Concept vehicle for fast candidate rejection before evaluating the full SDF
const FINGER_SEGMENTS: Array<{ ax: number; ay: number; az: number; bx: number; by: number; bz: number; rm: number }> = [];
for (const def of CHAIN_DEFS) {
  for (let k = 0; k < 3; k++) {
    const a = CANONICAL_JOINTS[def.joints[k]];
    const b = CANONICAL_JOINTS[def.joints[k + 1]];
    FINGER_SEGMENTS.push({
      ax: a[0],
      ay: a[1],
      az: a[2],
      bx: b[0],
      by: b[1],
      bz: b[2],
      rm: Math.max(def.radii[k], def.radii[k + 1]) + 0.055,
    });
  }
}

function coarseReject(x: number, y: number, z: number): boolean {
  // Palm / thenar / hypothenar bounding slab
  if (x > -0.32 && x < 0.29 && y > -0.1 && y < 0.59 && z > -0.12 && z < 0.14) return false;
  for (let i = 0; i < FINGER_SEGMENTS.length; i++) {
    const s = FINGER_SEGMENTS[i];
    const dx = s.bx - s.ax;
    const dy = s.by - s.ay;
    const dz = s.bz - s.az;
    const l2 = dx * dx + dy * dy + dz * dz;
    let t = ((x - s.ax) * dx + (y - s.ay) * dy + (z - s.az) * dz) / l2;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const qx = s.ax + dx * t - x;
    const qy = s.ay + dy * t - y;
    const qz = s.az + dz * t - z;
    if (qx * qx + qy * qy + qz * qz < s.rm * s.rm) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Skin weight chains
// ---------------------------------------------------------------------------

interface ChainWeights {
  bones: [number, number, number];
  radii: [number, number, number, number];
  jx: [number, number, number, number];
  jy: [number, number, number, number];
  jz: [number, number, number, number];
  len: [number, number, number];
  arc: [number, number, number, number];
}

const WEIGHT_CHAINS: ChainWeights[] = CHAIN_DEFS.map((def) => {
  const jx: number[] = [];
  const jy: number[] = [];
  const jz: number[] = [];
  for (let k = 0; k < 4; k++) {
    const j = CANONICAL_JOINTS[def.joints[k]];
    jx.push(j[0]);
    jy.push(j[1]);
    jz.push(j[2]);
  }
  const len: number[] = [];
  for (let k = 0; k < 3; k++) {
    len.push(Math.hypot(jx[k + 1] - jx[k], jy[k + 1] - jy[k], jz[k + 1] - jz[k]));
  }
  return {
    bones: def.bones,
    radii: def.radii,
    jx: jx as [number, number, number, number],
    jy: jy as [number, number, number, number],
    jz: jz as [number, number, number, number],
    len: len as [number, number, number],
    arc: [0, len[0], len[0] + len[1], len[0] + len[1] + len[2]],
  };
});

const BONE_BLEND = 0.028;

function assignWeights(px: number, py: number, pz: number): [number, number, number] {
  let bestScore = Infinity;
  let bestChain = 0;
  let bestDist = 0;
  let bestRLocal = 0;
  let bestArc = 0;

  for (let c = 0; c < WEIGHT_CHAINS.length; c++) {
    const ch = WEIGHT_CHAINS[c];
    for (let k = 0; k < 3; k++) {
      const ax = ch.jx[k];
      const ay = ch.jy[k];
      const az = ch.jz[k];
      const dx = ch.jx[k + 1] - ax;
      const dy = ch.jy[k + 1] - ay;
      const dz = ch.jz[k + 1] - az;
      const l2 = dx * dx + dy * dy + dz * dz;
      let t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / l2;
      const tc = t < 0 ? 0 : t > 1 ? 1 : t;
      const qx = ax + dx * tc - px;
      const qy = ay + dy * tc - py;
      const qz = az + dz * tc - pz;
      const dist = Math.sqrt(qx * qx + qy * qy + qz * qz);
      const rl = ch.radii[k] + (ch.radii[k + 1] - ch.radii[k]) * tc;
      const score = dist - rl;
      if (score < bestScore) {
        bestScore = score;
        bestChain = c;
        bestDist = dist;
        bestRLocal = rl;
        let arc = ch.arc[k] + tc * ch.len[k];
        if (k === 0 && t < 0) arc = t * ch.len[0];
        bestArc = arc;
      }
    }
  }

  const ch = WEIGHT_CHAINS[bestChain];
  const radial = 1 - smoothstep(bestRLocal + 0.004, bestRLocal + 0.038, bestDist);
  const f0 = smoothstep(-0.012, 0.034, bestArc) * radial;
  const f1 = smoothstep(ch.arc[1] - BONE_BLEND, ch.arc[1] + BONE_BLEND, bestArc);
  const f2 = smoothstep(ch.arc[2] - BONE_BLEND, ch.arc[2] + BONE_BLEND, bestArc);

  const entries: Array<[number, number]> = [
    [0, 1 - f0],
    [ch.bones[0], f0 * (1 - f1)],
    [ch.bones[1], f1 * (1 - f2)],
    [ch.bones[2], f2],
  ];
  entries.sort((a, b) => b[1] - a[1]);
  const bA = entries[0][0];
  const wA = entries[0][1];
  const bB = entries[1][0];
  return [bA, bB, wA];
}

// ---------------------------------------------------------------------------
// Cloud generation
// ---------------------------------------------------------------------------

export interface HandCloud {
  count: number;
  position: Float32Array;
  normal: Float32Array;
  bones: Float32Array;
  weight: Float32Array;
  rand: Float32Array;
}

function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let cachedCloud: HandCloud | null = null;

export function getHandCloud(): HandCloud {
  if (!cachedCloud) cachedCloud = buildCloud();
  return cachedCloud;
}

function buildCloud(): HandCloud {
  const rand = mulberry32(0x51a7c0de);
  const position = new Float32Array(TARGET_POINTS * 3);
  const normal = new Float32Array(TARGET_POINTS * 3);
  const bones = new Float32Array(TARGET_POINTS * 2);
  const weight = new Float32Array(TARGET_POINTS);
  const rnd = new Float32Array(TARGET_POINTS * 3);

  const X0 = -0.54;
  const XS = 0.86;
  const Y0 = -0.11;
  const YS = 1.2;
  const Z0 = -0.1;
  const ZS = 0.25;
  const EPS = 0.0045;
  const maxTries = TARGET_POINTS * 90;

  let n = 0;
  let tries = 0;
  while (n < TARGET_POINTS && tries < maxTries) {
    tries++;
    const x = X0 + rand() * XS;
    const y = Y0 + rand() * YS;
    const z = Z0 + rand() * ZS;
    if (coarseReject(x, y, z)) continue;
    const d = handSDF(x, y, z);
    if (d > EPS || d < -EPS) continue;

    const e = 0.0016;
    const gx = handSDF(x + e, y, z) - handSDF(x - e, y, z);
    const gy = handSDF(x, y + e, z) - handSDF(x, y - e, z);
    const gz = handSDF(x, y, z + e) - handSDF(x, y, z - e);
    const gl = Math.hypot(gx, gy, gz);
    if (gl < 1e-6) continue;
    const nx = gx / gl;
    const ny = gy / gl;
    const nz = gz / gl;
    // One Newton step snaps the point exactly onto the surface
    const px = x - d * nx;
    const py = y - d * ny;
    const pz = z - d * nz;

    const [bA, bB, wA] = assignWeights(px, py, pz);

    position[n * 3] = px;
    position[n * 3 + 1] = py;
    position[n * 3 + 2] = pz;
    normal[n * 3] = nx;
    normal[n * 3 + 1] = ny;
    normal[n * 3 + 2] = nz;
    bones[n * 2] = bA;
    bones[n * 2 + 1] = bB;
    weight[n] = wA;
    rnd[n * 3] = rand();
    rnd[n * 3 + 1] = rand();
    rnd[n * 3 + 2] = rand();
    n++;
  }

  // Candidate's hand: not enough accepted samples -> slightly smaller cloud is fine
  return {
    count: n,
    position: position.subarray(0, n * 3),
    normal: normal.subarray(0, n * 3),
    bones: bones.subarray(0, n * 2),
    weight: weight.subarray(0, n),
    rand: rnd.subarray(0, n * 3),
  };
}

// ---------------------------------------------------------------------------
// Per-frame bone transforms from MediaPipe landmarks
// ---------------------------------------------------------------------------

const BONE_ENDPOINTS: Array<[number, number]> = [
  [1, 2],
  [2, 3],
  [3, 4],
  [5, 6],
  [6, 7],
  [7, 8],
  [9, 10],
  [10, 11],
  [11, 12],
  [13, 14],
  [14, 15],
  [15, 16],
  [17, 18],
  [18, 19],
  [19, 20],
];

export interface HandPose {
  /** 16 column-major mat4 bone transforms, bone 0 = palm. */
  matrices: Float32Array;
  mirror: number;
  palmScale: number;
  palmWorld: [number, number, number];
}

type Mat3 = [number, number, number, number, number, number, number, number, number];

function basisFromTwo(ux: number, uy: number, uz: number, vx: number, vy: number, vz: number): Mat3 {
  let e1x = ux;
  let e1y = uy;
  let e1z = uz;
  const l1 = Math.hypot(e1x, e1y, e1z) || 1;
  e1x /= l1;
  e1y /= l1;
  e1z /= l1;
  const dv = vx * e1x + vy * e1y + vz * e1z;
  let e2x = vx - e1x * dv;
  let e2y = vy - e1y * dv;
  let e2z = vz - e1z * dv;
  const l2 = Math.hypot(e2x, e2y, e2z) || 1;
  e2x /= l2;
  e2y /= l2;
  e2z /= l2;
  const e3x = e1y * e2z - e1z * e2y;
  const e3y = e1z * e2x - e1x * e2z;
  const e3z = e1x * e2y - e1y * e2x;
  // columns: e1, e2, e3 (row-major flattened as rows? store as columns c0,c1,c2)
  return [e1x, e1y, e1z, e2x, e2y, e2z, e3x, e3y, e3z];
}

/** Minimal-arc rotation taking unit vector a to unit vector b (row-major 3x3). */
function rotationFromTo(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number
): Mat3 {
  const c = Math.max(-1, Math.min(1, ax * bx + ay * by + az * bz));
  if (c > 0.999999) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (c < -0.999999) {
    // 180°: pick any perpendicular axis
    let px = -ay;
    let py = ax;
    let pz = 0;
    if (px * px + py * py < 1e-6) {
      px = 0;
      py = -az;
      pz = ay;
    }
    const l = Math.hypot(px, py, pz) || 1;
    px /= l;
    py /= l;
    pz /= l;
    return [2 * px * px - 1, 2 * px * py, 2 * px * pz, 2 * px * py, 2 * py * py - 1, 2 * py * pz, 2 * px * pz, 2 * py * pz, 2 * pz * pz - 1];
  }
  let kx = ay * bz - az * by;
  let ky = az * bx - ax * bz;
  let kz = ax * by - ay * bx;
  const s = Math.hypot(kx, ky, kz);
  if (s < 1e-8) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  kx /= s;
  ky /= s;
  kz /= s;
  const k = 1 - c;
  return [
    c + kx * kx * k,
    kx * ky * k - kz * s,
    kx * kz * k + ky * s,
    ky * kx * k + kz * s,
    c + ky * ky * k,
    ky * kz * k - kx * s,
    kz * kx * k - ky * s,
    kz * ky * k + kx * s,
    c + kz * kz * k,
  ];
}

function writeBoneMatrix(
  out: Float32Array,
  bone: number,
  R: Mat3,
  scale: number,
  tx: number,
  ty: number,
  tz: number
): void {
  const o = bone * 16;
  out[o] = R[0] * scale;
  out[o + 1] = R[3] * scale;
  out[o + 2] = R[6] * scale;
  out[o + 3] = 0;
  out[o + 4] = R[1] * scale;
  out[o + 5] = R[4] * scale;
  out[o + 6] = R[7] * scale;
  out[o + 7] = 0;
  out[o + 8] = R[2] * scale;
  out[o + 9] = R[5] * scale;
  out[o + 10] = R[8] * scale;
  out[o + 11] = 0;
  out[o + 12] = tx;
  out[o + 13] = ty;
  out[o + 14] = tz;
  out[o + 15] = 1;
}

const CX = CANONICAL_JOINTS.map((j) => j[0]);
const CY = CANONICAL_JOINTS.map((j) => j[1]);
const CZ = CANONICAL_JOINTS.map((j) => j[2]);

// Canonical triangle orientation for handedness / mirror auto-detection
const CANON_CROSS_Z =
  (CX[5] - CX[0]) * (CY[17] - CY[0]) - (CY[5] - CY[0]) * (CX[17] - CX[0]);

export function computeHandPose(
  landmarks: readonly Vec3[],
  width: number,
  height: number
): HandPose {
  const matrices = new Float32Array(HAND_BONE_COUNT * 16);
  const ax = new Float32Array(21);
  const ay = new Float32Array(21);
  const az = new Float32Array(21);
  for (let i = 0; i < 21; i++) {
    const p = landmarks[i];
    ax[i] = p.x * width;
    ay[i] = (1 - p.y) * height;
    az[i] = -p.z * width;
  }

  // Auto-detect whether the canonical hand must be mirrored across X
  const ux0 = ax[5] - ax[0];
  const uy0 = ay[5] - ay[0];
  const vx0 = ax[17] - ax[0];
  const vy0 = ay[17] - ay[0];
  const actualCrossZ = ux0 * vy0 - uy0 * vx0;
  const mirror = CANON_CROSS_Z * actualCrossZ >= 0 ? 1 : -1;

  const jx = (i: number): number => CX[i] * mirror;
  const jy = (i: number): number => CY[i];
  const jz = (i: number): number => CZ[i];

  // --- Palm bone: similarity transform from canonical (0, 5, 17) to actual ---
  const c5x = jx(5), c5y = jy(5), c5z = jz(5);
  const c17x = jx(17), c17y = jy(17), c17z = jz(17);
  const a5x = ax[5] - ax[0], a5y = ay[5] - ay[0], a5z = az[5] - az[0];
  const a17x = ax[17] - ax[0], a17y = ay[17] - ay[0], a17z = az[17] - az[0];
  const C = basisFromTwo(c5x, c5y, c5z, c17x, c17y, c17z);
  const A = basisFromTwo(a5x, a5y, a5z, a17x, a17y, a17z);
  // R = A * C^T, where A/C are stored column-major [c0(3), c1(3), c2(3)]
  const R: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let r = 0; r < 3; r++) {
    for (let k = 0; k < 3; k++) {
      let s = 0;
      for (let j = 0; j < 3; j++) s += A[j * 3 + r] * C[j * 3 + k];
      R[r * 3 + k] = s;
    }
  }
  const lenCan5 = Math.hypot(c5x, c5y, c5z) || 1;
  const lenCan17 = Math.hypot(c17x, c17y, c17z) || 1;
  const lenAct5 = Math.hypot(a5x, a5y, a5z) || 1;
  const lenAct17 = Math.hypot(a17x, a17y, a17z) || 1;
  let scale = 0.5 * (lenAct5 / lenCan5 + lenAct17 / lenCan17);
  if (!(scale > 0.01)) scale = 0.01;
  writeBoneMatrix(matrices, 0, R, scale, ax[0], ay[0], az[0]);

  // --- Finger bones: rigid rotation + length scale from canonical bone to actual bone ---
  for (let b = 0; b < 15; b++) {
    const [ia, ib] = BONE_ENDPOINTS[b];
    const cax = jx(ia), cay = jy(ia), caz = jz(ia);
    const cbx = jx(ib), cby = jy(ib), cbz = jz(ib);
    let dcx = cbx - cax;
    let dcy = cby - cay;
    let dcz = cbz - caz;
    const lc = Math.hypot(dcx, dcy, dcz) || 1;
    dcx /= lc;
    dcy /= lc;
    dcz /= lc;
    let dax = ax[ib] - ax[ia];
    let day = ay[ib] - ay[ia];
    let daz = az[ib] - az[ia];
    const la = Math.hypot(dax, day, daz) || 1;
    dax /= la;
    day /= la;
    daz /= la;
    // Canonical lengths are in hand-length units while actual lengths are in pixels,
    // so the natural scale is ~palmScale (hand pixels per hand unit). Clamp relative to it.
    let s = la / lc;
    if (!(s > scale * 0.35)) s = scale * 0.35;
    if (s > scale * 2.0) s = scale * 2.0;
    const Rb = rotationFromTo(dcx, dcy, dcz, dax, day, daz);
    // t = actualJointA - Rb * s * canonicalJointA
    const tx = ax[ia] - (Rb[0] * cax + Rb[1] * cay + Rb[2] * caz) * s;
    const ty = ay[ia] - (Rb[3] * cax + Rb[4] * cay + Rb[5] * caz) * s;
    const tz = az[ia] - (Rb[6] * cax + Rb[7] * cay + Rb[8] * caz) * s;
    writeBoneMatrix(matrices, b + 1, Rb, s, tx, ty, tz);
  }

  const pcx = (ax[0] + ax[5] + ax[9] + ax[13] + ax[17]) / 5;
  const pcy = (ay[0] + ay[5] + ay[9] + ay[13] + ay[17]) / 5;
  const pcz = (az[0] + az[5] + az[9] + az[13] + az[17]) / 5;

  return { matrices, mirror, palmScale: scale, palmWorld: [pcx, pcy, pcz] };
}

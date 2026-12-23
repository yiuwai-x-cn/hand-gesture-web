import { soundSynth } from '../core/soundSynth';
import {
  PF_BACKDROP_FS,
  PF_COMPOSITE_FS,
  PF_COPY_FS,
  PF_CORE_FS,
  PF_CORE_VS,
  PF_FS_VS,
  PF_METRICS_FS,
  PF_PARTICLE_FS,
  PF_PARTICLE_VS,
  PF_POST_BRIGHT_FS,
  PF_POST_UP_FS,
  PF_SHOCK_FS,
  PF_SHOCK_VS,
  PF_SIM_POS_FS,
  PF_SIM_VEL_FS,
  PF_STAR_FS,
  PF_STAR_VS,
  PF_STREAK_FS,
} from '../core/particleFxShaders';
import type { ExperimentModule, GestureGuideItem, HandFrame, TelemetryItem, Vec2 } from '../types/hand';

/**
 * MOD-02 — Stellar Forge (WebGL2).
 *
 * 16k GPU-simulated particles morph between 3D quantum formations; the palm is a
 * gravity well (fist compresses the field into a forge core, open palm vents it).
 * The game loop asks the player to park the capture gauge inside a target band,
 * keep it there, and ignite before the core goes critical.
 *
 * Rendering: HDR RGBA16F scene (nebula backdrop + star field + velocity-stretched
 * particle quads + accretion flare + shock rings) -> bright pass -> 4-level bloom
 * -> anamorphic streak -> filmic composite (barrel, CA, vignette, ACES, grade, grain).
 */

type RGB = [number, number, number];

interface FormationDef {
  id: string;
  label: string;
  code: string;
  tintA: RGB;
  tintB: RGB;
  /** preferred camera tilt (rad) so each shape reads clearly from the front */
  tilt: number;
  /** world scale applied to the generated point cloud (keeps every shape in the same visual weight) */
  scale: number;
}

const TAU = Math.PI * 2;
const BEST_KEY = 'kinetic-lab.mod02.best';
const PULL_GAIN = 0.6;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(a: number, b: number, x: number): number {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

function lerpRGB(a: RGB, b: RGB, t: number): RGB {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(1e-6, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

/** HSL (sRGB) -> linear RGB, matching the ACES + gamma 2.2 pipeline. */
function hslLinear(h: number, s: number, l: number): RGB {
  h = ((h % 1) + 1) % 1;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const hue = (t: number): number => {
    t = ((t % 1) + 1) % 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 0.5) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return [Math.pow(hue(h + 1 / 3), 2.2), Math.pow(hue(h), 2.2), Math.pow(hue(h - 1 / 3), 2.2)];
}

const FORMATIONS: FormationDef[] = [
  {
    id: 'galaxy',
    label: '旋涡星系',
    code: 'GALAXY',
    tintA: hslLinear(0.1, 0.85, 0.62),
    tintB: hslLinear(0.6, 0.9, 0.6),
    tilt: 0.62,
    scale: 1.0,
  },
  {
    id: 'orbit',
    label: '量子轨道',
    code: 'ORBITAL',
    tintA: hslLinear(0.52, 0.9, 0.6),
    tintB: hslLinear(0.75, 0.85, 0.62),
    tilt: 0.34,
    scale: 1.12,
  },
  {
    id: 'torus',
    label: '拓扑环面',
    code: 'TORUS-KNOT',
    tintA: hslLinear(0.48, 0.9, 0.6),
    tintB: hslLinear(0.75, 0.85, 0.62),
    tilt: 0.5,
    scale: 1.28,
  },
  {
    id: 'helix',
    label: '双螺旋链',
    code: 'DNA-HELIX',
    tintA: hslLinear(0.44, 0.9, 0.6),
    tintB: hslLinear(0.86, 0.85, 0.62),
    tilt: 0.26,
    scale: 0.9,
  },
  {
    id: 'tesseract',
    label: '超立方阵',
    code: 'TESSERACT',
    tintA: hslLinear(0.54, 0.9, 0.6),
    tintB: hslLinear(0.72, 0.85, 0.62),
    tilt: 0.42,
    scale: 1.12,
  },
];

const FORMATION_SEEDS: Record<string, number> = {
  galaxy: 9101,
  orbit: 4207,
  torus: 7333,
  helix: 5501,
  tesseract: 8804,
};

/** Per-particle target position (xyz) and packed colour (rgb linear + size factor). */
function generateFormation(id: string, count: number, scale = 1): { pos: Float32Array; col: Float32Array; meanR: number } {
  const rng = mulberry32(FORMATION_SEEDS[id] ?? 1337);
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 4);
  const g = (): number => gauss(rng);

  const warm = hslLinear(0.1, 0.85, 0.66);
  const cyan = hslLinear(0.52, 0.95, 0.62);
  const blue = hslLinear(0.63, 0.95, 0.58);
  const violet = hslLinear(0.75, 0.9, 0.62);
  const magenta = hslLinear(0.86, 0.9, 0.64);
  const emerald = hslLinear(0.43, 0.95, 0.6);
  const white = hslLinear(0.1, 0.42, 0.84);

  // Tesseract projection is static; precompute once.
  let tess: { pts: number[][]; edges: [number, number][]; scale: number } | null = null;
  if (id === 'tesseract') {
    const ca = Math.cos(0.62);
    const sa = Math.sin(0.62);
    const cb = Math.cos(0.54);
    const sb = Math.sin(0.54);
    const cc2 = Math.cos(0.36);
    const sc2 = Math.sin(0.36);
    const pts: number[][] = [];
    for (let m = 0; m < 16; m++) {
      let a = m & 1 ? 1 : -1;
      let b = m & 2 ? 1 : -1;
      let d = m & 4 ? 1 : -1;
      let w = m & 8 ? 1 : -1;
      let t = a * ca - b * sa;
      b = a * sa + b * ca;
      a = t;
      t = d * cb - w * sb;
      w = d * sb + w * cb;
      d = t;
      t = a * cc2 - w * sc2;
      w = a * sc2 + w * cc2;
      a = t;
      const k = 1.9 / (2.9 - w);
      pts.push([a * k, b * k, d * k]);
    }
    let maxR = 0.001;
    for (const q of pts) maxR = Math.max(maxR, Math.hypot(q[0], q[1], q[2]));
    const edges: [number, number][] = [];
    for (let m = 0; m < 16; m++) {
      for (let bit = 0; bit < 4; bit++) {
        const n = m | (1 << bit);
        if (n !== m) edges.push([m, n]);
      }
    }
    tess = { pts, edges, scale: 3.35 / maxR };
  }

  let rSum = 0;
  for (let i = 0; i < count; i++) {
    let x = 0;
    let y = 0;
    let z = 0;
    let c: RGB = cyan;
    let sz = 0.62 + rng() * 0.42;

    if (id === 'galaxy') {
      if (rng() < 0.075) {
        // central bulge
        const u = rng() * 2 - 1;
        const phi = rng() * TAU;
        const sq = Math.sqrt(1 - u * u);
        const rr = 0.12 + Math.pow(rng(), 0.72) * 0.98;
        x = Math.cos(phi) * sq * rr;
        y = u * rr * 0.72;
        z = Math.sin(phi) * sq * rr;
        c = lerpRGB(warm, white, rng() * 0.55);
        sz = 0.55 + rng() * 0.5;
      } else {
        const arms = 4;
        const r = 0.24 + Math.pow(rng(), 0.62) * 5.5;
        const arm = i % arms;
        const warp = 1.44 * Math.pow(r, 0.86);
        const spread = 0.23 * Math.sin(Math.min(1, r / 5.5) * Math.PI) + 0.06;
        const ang = (arm / arms) * TAU + warp + g() * spread;
        const rad = r + g() * (0.1 + r * 0.035);
        x = Math.cos(ang) * rad;
        z = Math.sin(ang) * rad;
        y = g() * (0.05 + r * 0.042) * (1.15 - r * 0.1);
        const t = clamp(r / 5.5, 0, 1);
        c = t < 0.35 ? lerpRGB(warm, cyan, t / 0.35) : lerpRGB(cyan, blue, (t - 0.35) / 0.65);
        if (rng() < 0.05) {
          c = lerpRGB(magenta, warm, rng() * 0.35);
          sz = 1.2 + rng() * 0.6;
        } else if (rng() < 0.035) {
          sz = 1.4 + rng() * 0.5;
        }
      }
    } else if (id === 'orbit') {
      const pick = rng();
      if (pick < 0.07) {
        // nucleus
        const u = rng() * 2 - 1;
        const phi = rng() * TAU;
        const sq = Math.sqrt(1 - u * u);
        const rr = Math.abs(g()) * 0.32;
        x = Math.cos(phi) * sq * rr;
        y = u * rr;
        z = Math.sin(phi) * sq * rr;
        c = lerpRGB(white, warm, 0.35);
        sz = 0.7 + rng() * 0.6;
      } else if (pick < 0.27) {
        // s shell
        const u = rng() * 2 - 1;
        const phi = rng() * TAU;
        const sq = Math.sqrt(1 - u * u);
        const rr = 1.18 + g() * 0.16;
        x = Math.cos(phi) * sq * rr;
        y = u * rr;
        z = Math.sin(phi) * sq * rr;
        c = cyan;
      } else if (pick < 0.62) {
        // p_x / p_y / p_z dumbbells
        const axis = i % 3;
        const side = rng() < 0.5 ? -1 : 1;
        const rr = 0.95 + Math.abs(g()) * 1.0;
        const spread = 0.33;
        x = axis === 0 ? side * rr : g() * spread;
        y = axis === 1 ? side * rr : g() * spread;
        z = axis === 2 ? side * rr : g() * spread;
        c = axis === 0 ? cyan : axis === 1 ? emerald : violet;
      } else if (pick < 0.84) {
        // d_z2: torus + polar lobes
        if (rng() < 0.68) {
          const ang = rng() * TAU;
          const rad = 2.15 + g() * 0.26;
          x = Math.cos(ang) * rad;
          z = Math.sin(ang) * rad;
          y = g() * 0.22;
          c = lerpRGB(cyan, violet, 0.55);
        } else {
          const side = rng() < 0.5 ? -1 : 1;
          const rr = 2.0 + Math.abs(g()) * 0.7;
          x = g() * 0.35;
          y = side * rr;
          z = g() * 0.35;
          c = violet;
        }
      } else {
        // sparse outer shell
        const u = rng() * 2 - 1;
        const phi = rng() * TAU;
        const sq = Math.sqrt(1 - u * u);
        const rr = 3.55 + g() * 0.45;
        x = Math.cos(phi) * sq * rr;
        y = u * rr;
        z = Math.sin(phi) * sq * rr;
        c = lerpRGB(violet, blue, 0.4);
      }
    } else if (id === 'torus') {
      const u = rng() * TAU;
      const R = 2.25;
      const rt = 0.82;
      const rr = R + rt * Math.cos(3 * u);
      x = rr * Math.cos(2 * u) + g() * 0.15;
      y = rt * Math.sin(3 * u) * 1.55 + g() * 0.15;
      z = rr * Math.sin(2 * u) + g() * 0.15;
      const t = 0.5 + 0.5 * Math.sin(u);
      c = lerpRGB(cyan, violet, t);
      if (rng() < 0.04) sz = 1.3 + rng() * 0.5;
    } else if (id === 'helix') {
      const h = (rng() - 0.5) * 8.4;
      const baseAngle = h * 1.52;
      const rad = 1.85;
      if (rng() < 0.14) {
        const f = rng();
        const ax = Math.cos(baseAngle) * rad;
        const az = Math.sin(baseAngle) * rad;
        x = ax * (1 - 2 * f) + g() * 0.04;
        y = h + g() * 0.04;
        z = az * (1 - 2 * f) + g() * 0.04;
        c = lerpRGB(white, warm, 0.45);
      } else {
        const strand = i & 1;
        const a = baseAngle + strand * Math.PI;
        const rr = rad + g() * 0.1;
        x = Math.cos(a) * rr;
        y = h + g() * 0.06;
        z = Math.sin(a) * rr;
        c = strand === 0 ? lerpRGB(emerald, cyan, 0.45) : lerpRGB(magenta, violet, 0.35);
      }
    } else if (tess) {
      if (rng() < 0.022) {
        const q = tess.pts[Math.floor(rng() * 16)];
        x = q[0] * tess.scale + g() * 0.055;
        y = q[1] * tess.scale + g() * 0.055;
        z = q[2] * tess.scale + g() * 0.055;
        c = lerpRGB(cyan, violet, 0.25 + 0.5 * rng());
        sz = 1.2 + rng() * 0.45;
      } else {
        const e = tess.edges[Math.floor(rng() * tess.edges.length)];
        const f = rng();
        const p0 = tess.pts[e[0]];
        const p1 = tess.pts[e[1]];
        x = (p0[0] + (p1[0] - p0[0]) * f) * tess.scale + g() * 0.03;
        y = (p0[1] + (p1[1] - p0[1]) * f) * tess.scale + g() * 0.03;
        z = (p0[2] + (p1[2] - p0[2]) * f) * tess.scale + g() * 0.03;
        c = lerpRGB(cyan, violet, 0.35 + 0.65 * Math.sin(f * Math.PI));
        sz = 0.55 + rng() * 0.35;
        if (rng() < 0.04) sz = 1.25 + rng() * 0.5;
      }
    }

    rSum += Math.hypot(x, y, z);
    pos[i * 3] = x;
    pos[i * 3 + 1] = y;
    pos[i * 3 + 2] = z;
    col[i * 4] = c[0];
    col[i * 4 + 1] = c[1];
    col[i * 4 + 2] = c[2];
    col[i * 4 + 3] = sz;
  }

  if (scale !== 1) {
    for (let i = 0; i < count * 3; i++) pos[i] *= scale;
  }
  return { pos, col, meanR: (rSum / count) * scale };
}

// ---------------------------------------------------------------------------
// Math helpers (column-major mat4)
// ---------------------------------------------------------------------------

function matIdentity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function matMul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function matTranslate(x: number, y: number, z: number): Float32Array {
  const m = matIdentity();
  m[12] = x;
  m[13] = y;
  m[14] = z;
  return m;
}

function matRotX(a: number): Float32Array {
  const c = Math.cos(a);
  const s = Math.sin(a);
  const m = matIdentity();
  m[5] = c;
  m[6] = s;
  m[9] = -s;
  m[10] = c;
  return m;
}

function matRotY(a: number): Float32Array {
  const c = Math.cos(a);
  const s = Math.sin(a);
  const m = matIdentity();
  m[0] = c;
  m[2] = -s;
  m[8] = s;
  m[10] = c;
  return m;
}

function matScale(s: number): Float32Array {
  const m = matIdentity();
  m[0] = s;
  m[5] = s;
  m[10] = s;
  return m;
}

function matPerspective(fovY: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovY / 2);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

function matInvert(m: Float32Array): Float32Array {
  const inv = new Float32Array(16);
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (Math.abs(det) < 1e-12) return matIdentity();
  const invDet = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}

function xformPoint(m: Float32Array, x: number, y: number, z: number): RGB {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

/** Float32 -> IEEE-754 half (for RGBA16F fallback uploads only). */
function floatToHalfArray(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const f = src[i];
    const buf = new Float32Array(1);
    buf[0] = f;
    const bits = new Uint32Array(buf.buffer)[0];
    const sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) - 127 + 15;
    let frac = (bits >> 13) & 0x3ff;
    if (exp <= 0) {
      if (exp < -10) {
        out[i] = sign;
        continue;
      }
      frac = (frac | 0x400) >> (1 - exp);
      out[i] = sign | frac;
    } else if (exp >= 31) {
      out[i] = sign | 0x7c00;
    } else {
      out[i] = sign | (exp << 10) | frac;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// GL helpers
// ---------------------------------------------------------------------------

interface RT {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  w: number;
  h: number;
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string, label: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error(`${label}: createShader failed`);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`${label}: ${log}`);
  }
  return sh;
}

class GLProg {
  public readonly prog: WebGLProgram;
  private locs = new Map<string, WebGLUniformLocation | null>();

  constructor(
    private readonly gl: WebGL2RenderingContext,
    vsSrc: string,
    fsSrc: string,
    name: string
  ) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc, `${name}.vs`);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc, `${name}.fs`);
    const prog = gl.createProgram();
    if (!prog) throw new Error(`${name}: createProgram failed`);
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`${name}: link failed ${log}`);
    }
    this.prog = prog;
  }

  public use(): void {
    this.gl.useProgram(this.prog);
  }

  private loc(name: string): WebGLUniformLocation | null {
    let l = this.locs.get(name);
    if (l === undefined) {
      l = this.gl.getUniformLocation(this.prog, name);
      this.locs.set(name, l);
    }
    return l;
  }

  public f(name: string, v: number): void {
    this.gl.uniform1f(this.loc(name), v);
  }

  public i(name: string, v: number): void {
    this.gl.uniform1i(this.loc(name), v);
  }

  public i2(name: string, x: number, y: number): void {
    this.gl.uniform2i(this.loc(name), x, y);
  }

  public v2(name: string, x: number, y: number): void {
    this.gl.uniform2f(this.loc(name), x, y);
  }

  public v3(name: string, x: number, y: number, z: number): void {
    this.gl.uniform3f(this.loc(name), x, y, z);
  }

  public m4(name: string, m: Float32Array): void {
    this.gl.uniformMatrix4fv(this.loc(name), false, m);
  }

  public tex(name: string, unit: number, tex: WebGLTexture | null): void {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(this.gl.TEXTURE_2D, tex);
    this.gl.uniform1i(this.loc(name), unit);
  }
}

const makeInfoPop = (text: string, kind: string, until: number): { text: string; kind: string; until: number } => ({
  text,
  kind,
  until,
});

export class ParticleFieldModule implements ExperimentModule {
  public readonly id = 'particles-3d';
  public readonly code = 'MOD-02';
  public readonly title = '3D量子粒子';
  public readonly subtitle = 'STELLAR FORGE';

  private root: HTMLElement | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private gl: WebGL2RenderingContext | null = null;
  private emptyVao: WebGLVertexArrayObject | null = null;

  // sim
  private simW = 128;
  private simH = 128;
  private particleCount = 16384;
  private simFmt = 0;
  private simType = 0;
  private sceneFmt = 0;
  private seedTex: WebGLTexture | null = null;
  private formPosTex: WebGLTexture[] = [];
  private formColTex: WebGLTexture[] = [];
  private posRT: RT[] = [];
  private velRT: RT[] = [];
  private fromPosRT: RT | null = null;
  private metricRT: RT | null = null;
  private metricBytes = new Uint8Array(4);
  private posIdx = 0;

  // post
  private rtScene: RT | null = null;
  private rtHalf: RT | null = null;
  private rtQuarter: RT | null = null;
  private rtEighth: RT | null = null;
  private rtSixteenth: RT | null = null;
  private rtStreakA: RT | null = null;
  private rtStreakB: RT | null = null;

  // stars
  private starVao: WebGLVertexArrayObject | null = null;
  private starBuf: WebGLBuffer | null = null;
  private starCount = 0;
  private starPixelScale = 1;

  // programs
  private progSimVel!: GLProg;
  private progSimPos!: GLProg;
  private progCopy!: GLProg;
  private progMetrics!: GLProg;
  private progBackdrop!: GLProg;
  private progStar!: GLProg;
  private progParticle!: GLProg;
  private progCore!: GLProg;
  private progShock!: GLProg;
  private progDown!: GLProg;
  private progUp!: GLProg;
  private progStreak!: GLProg;
  private progComposite!: GLProg;

  // camera / transform
  private rw = 2;
  private rh = 2;
  private halfW = 9;
  private halfH = 5;
  // framing: world half-extents that must stay visible + vertical composition offset
  private frameH = 7.2;
  private frameW = 6.3;
  private shiftY = 0.75;
  private focal = 800;
  private viewProj = matIdentity();
  private model = matIdentity();
  private starModel = matIdentity();

  // animation
  private simTime = 0;
  private reveal = 0;
  private formationIndex = 0;
  private colFromIdx = 0;
  private colToIdx = 0;
  private morphT = 1;
  private lastVictorySwitch = -1e9;
  private rotX = 0.62;
  private rotY = 0;
  private spinY = 0;
  private prevPinch: Vec2 | null = null;
  private targetScale = 1;
  private curScale = 1;
  private tintA: RGB = [0.6, 0.4, 0.2];
  private tintB: RGB = [0.2, 0.45, 0.75];

  // physics / hand field
  private pull = 0;
  // solver constants (tuned for responsive analog squeeze control)
  private simStiff = 6.0;
  private simCurl = 0.45;
  private simDamp = 3.0;
  // look tuning (exposed so the render chain can be balanced without touching shaders)
  private tuneBright = 0.92;
  private tuneCoreIdle = 0.16;
  private tuneThreshold = 0.72;
  private tuneBloomI = 0.62;
  private tuneStreakI = 0.18;
  private tuneExposure = 1.0;
  private push = 0;
  private meltdownLock = 0;
  private distMean = 0;
  private distSmooth = 3;
  private restDist = 3;
  private energy = 0;
  private charge = 0;
  private formMeanR: number[] = [];
  private curWorldHand: RGB = [0, 0, 0];
  private curLocalHand: RGB = [0, 0, 0];
  private curHandActive = false;
  private shock = {
    active: false,
    age: 1,
    dur: 0.95,
    strength: 0,
    world: [0, 0, 0] as RGB,
    local: [0, 0, 0] as RGB,
  };
  private flash = 0;
  private flashCol: RGB = [1, 0.85, 0.65];
  private alert = 0;

  // game state
  private stage = 1;
  private score = 0;
  private best = 0;
  private streak = 0;
  private state: 'run' | 'ignite' | 'timeout' = 'run';
  private transT = 0;
  private began = false;
  private hold = 0;
  private critical = 0;
  private alarmOn = false;
  private timeLeft = 26;
  private cfg = { lo: 0.32, hi: 0.66, crit: 0.8, holdNeed: 0.85, time: 26 };
  private popup = makeInfoPop('', '', 0);

  // DOM
  private dockButtons: HTMLButtonElement[] = [];
  private missionEl: HTMLElement | null = null;
  private elLvl: HTMLElement | null = null;
  private elTime: HTMLElement | null = null;
  private elScoreNum: HTMLElement | null = null;
  private elCombo: HTMLElement | null = null;
  private elFill: HTMLElement | null = null;
  private elBand: HTMLElement | null = null;
  private elCrit: HTMLElement | null = null;
  private elNum: HTMLElement | null = null;
  private elHoldFill: HTMLElement | null = null;
  private elHint: HTMLElement | null = null;
  private elPop: HTMLElement | null = null;
  private hudKey = { lvl: '', time: '', score: '', fill: '', hold: '', cls: '', hint: '', pop: '', band: '' };

  // -------------------------------------------------------------------------
  // Mount / unmount
  // -------------------------------------------------------------------------

  public mount(container: HTMLElement): void {
    const stage = document.createElement('div');
    stage.className = 'particle-stage';
    this.root = stage;

    const canvas = document.createElement('canvas');
    canvas.className = 'pf-canvas';
    stage.appendChild(canvas);
    this.canvas = canvas;

    const hud = document.createElement('div');
    hud.className = 'pf-hud';
    hud.innerHTML = `
      <div class="pf-mission" data-hud-control="true">
        <div class="pf-head">
          <span class="pf-title">STELLAR FORGE <em>// 星核锻造</em></span>
          <span class="pf-stat pf-lvl">LVL 01</span>
          <span class="pf-stat pf-time">26.0s</span>
          <span class="pf-stat pf-score"><b>0</b> <i>×1.00</i></span>
          <button type="button" class="pf-reset" title="重置任务">重置</button>
        </div>
        <div class="pf-gauge">
          <div class="pf-band"></div>
          <div class="pf-crit"></div>
          <div class="pf-fill"></div>
          <div class="pf-gauge-num">约束度 <b>0%</b></div>
        </div>
        <div class="pf-hold"><div class="pf-hold-fill"></div></div>
        <div class="pf-hint">半握拳开始约束 · 越握紧约束度越高</div>
      </div>
      <div class="pf-pop"></div>
    `;
    stage.appendChild(hud);

    this.missionEl = hud.querySelector('.pf-mission') as HTMLElement | null;
    this.elLvl = hud.querySelector('.pf-lvl') as HTMLElement | null;
    this.elTime = hud.querySelector('.pf-time') as HTMLElement | null;
    this.elScoreNum = hud.querySelector('.pf-score b') as HTMLElement | null;
    this.elCombo = hud.querySelector('.pf-score i') as HTMLElement | null;
    this.elFill = hud.querySelector('.pf-fill') as HTMLElement | null;
    this.elBand = hud.querySelector('.pf-band') as HTMLElement | null;
    this.elCrit = hud.querySelector('.pf-crit') as HTMLElement | null;
    this.elNum = hud.querySelector('.pf-gauge-num b') as HTMLElement | null;
    this.elHoldFill = hud.querySelector('.pf-hold-fill') as HTMLElement | null;
    this.elHint = hud.querySelector('.pf-hint') as HTMLElement | null;
    this.elPop = hud.querySelector('.pf-pop') as HTMLElement | null;
    hud.querySelector('.pf-reset')?.addEventListener('click', () => this.resetGame());

    const dock = document.createElement('div');
    dock.className = 'particle-dock';
    dock.setAttribute('data-hud-control', 'true');
    dock.innerHTML = `<div class="dock-title">FORMATION // MORPH</div>`;
    const btnGroup = document.createElement('div');
    btnGroup.className = 'dock-btn-group';
    this.dockButtons = FORMATIONS.map((f, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `dock-btn${idx === this.formationIndex ? ' active' : ''}`;
      btn.textContent = `${String(idx + 1).padStart(2, '0')} ${f.label}`;
      btn.addEventListener('click', () => this.selectFormation(idx));
      btnGroup.appendChild(btn);
      return btn;
    });
    dock.appendChild(btnGroup);
    stage.appendChild(dock);

    container.appendChild(stage);
    this.hudKey = { lvl: '', time: '', score: '', fill: '', hold: '', cls: '', hint: '', pop: '', band: '' };

    // reset transient state so remount is deterministic
    this.simTime = 0;
    this.reveal = 0;
    this.pull = 0;
    this.push = 0;
    this.meltdownLock = 0;
    this.distMean = 0;
    this.energy = 0;
    this.charge = 0;
    this.flash = 0;
    this.alert = 0;
    this.shock = { active: false, age: 1, dur: 0.95, strength: 0, world: [0, 0, 0], local: [0, 0, 0] };
    this.stage = 1;
    this.score = 0;
    this.streak = 0;
    this.state = 'run';
    this.began = false;
    this.hold = 0;
    this.critical = 0;
    this.alarmOn = false;
    this.morphT = 1;
    this.posIdx = 0;
    this.prevPinch = null;
    this.popup = makeInfoPop('', '', 0);
    this.best = this.loadBest();
    this.configStage();

    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      this.showFallback('当前浏览器不支持 WebGL2，无法渲染星核粒子场。');
      return;
    }
    this.gl = gl;

    const extF = gl.getExtension('EXT_color_buffer_float');
    const extH = gl.getExtension('EXT_color_buffer_half_float');
    if (extF) {
      this.simFmt = gl.RGBA32F;
      this.simType = gl.FLOAT;
      this.sceneFmt = gl.RGBA16F;
    } else if (extH) {
      this.simFmt = gl.RGBA16F;
      this.simType = gl.HALF_FLOAT;
      this.sceneFmt = gl.RGBA16F;
    } else {
      this.showFallback('当前设备不支持浮点渲染目标，无法启用星核粒子模拟。');
      return;
    }

    try {
      this.initGL();
    } catch (err) {
      console.error('[MOD-02] init failed', err);
      this.showFallback('粒子场着色器初始化失败，请尝试更新浏览器或显卡驱动。');
      return;
    }

    this.resize(window.innerWidth, window.innerHeight);
    this.syncHud(0, true);
  }

  private initGL(): void {
    const gl = this.gl!;
    const compact = window.innerWidth <= 860;
    const grid = compact ? 96 : 128;
    this.simW = grid;
    this.simH = grid;
    this.particleCount = grid * grid;

    // programs
    this.progSimVel = new GLProg(gl, PF_FS_VS, PF_SIM_VEL_FS, 'simVel');
    this.progSimPos = new GLProg(gl, PF_FS_VS, PF_SIM_POS_FS, 'simPos');
    this.progCopy = new GLProg(gl, PF_FS_VS, PF_COPY_FS, 'copy');
    this.progMetrics = new GLProg(gl, PF_FS_VS, PF_METRICS_FS, 'metrics');
    this.progBackdrop = new GLProg(gl, PF_FS_VS, PF_BACKDROP_FS, 'backdrop');
    this.progStar = new GLProg(gl, PF_STAR_VS, PF_STAR_FS, 'star');
    this.progParticle = new GLProg(gl, PF_PARTICLE_VS, PF_PARTICLE_FS, 'particle');
    this.progCore = new GLProg(gl, PF_CORE_VS, PF_CORE_FS, 'core');
    this.progShock = new GLProg(gl, PF_SHOCK_VS, PF_SHOCK_FS, 'shock');
    this.progDown = new GLProg(gl, PF_FS_VS, PF_POST_BRIGHT_FS, 'postDown');
    this.progUp = new GLProg(gl, PF_FS_VS, PF_POST_UP_FS, 'postUp');
    this.progStreak = new GLProg(gl, PF_FS_VS, PF_STREAK_FS, 'streak');
    this.progComposite = new GLProg(gl, PF_FS_VS, PF_COMPOSITE_FS, 'composite');

    this.emptyVao = gl.createVertexArray();

    // verify float render target completeness (fall back to 16F once if 32F is not renderable)
    if (this.simType === gl.FLOAT) {
      const test = this.createRT(4, 4, this.simFmt, this.simType, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, test.fbo);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.deleteFramebuffer(test.fbo);
      gl.deleteTexture(test.tex);
      if (!ok) {
        this.simFmt = gl.RGBA16F;
        this.simType = gl.HALF_FLOAT;
      }
    }

    // seeds
    const seeds = new Float32Array(this.particleCount * 4);
    const rng = mulberry32(20261223);
    for (let i = 0; i < seeds.length; i++) seeds[i] = rng();
    this.seedTex = this.createDataTex(this.simW, this.simH, seeds);

    // formations
    this.formPosTex = [];
    this.formColTex = [];
    this.formMeanR = [];
    let firstPos: Float32Array | null = null;
    for (let f = 0; f < FORMATIONS.length; f++) {
      const gen = generateFormation(FORMATIONS[f].id, this.particleCount, FORMATIONS[f].scale);
      this.formMeanR.push(gen.meanR);
      const packed = new Float32Array(this.particleCount * 4);
      for (let i = 0; i < this.particleCount; i++) {
        packed[i * 4] = gen.pos[i * 3];
        packed[i * 4 + 1] = gen.pos[i * 3 + 1];
        packed[i * 4 + 2] = gen.pos[i * 3 + 2];
        packed[i * 4 + 3] = 1;
      }
      if (f === this.formationIndex) firstPos = packed;
      this.formPosTex.push(this.createDataTex(this.simW, this.simH, packed));
      this.formColTex.push(this.createDataTex(this.simW, this.simH, gen.col));
    }
    if (!firstPos) firstPos = new Float32Array(this.particleCount * 4);
    this.restDist = this.formMeanR[this.formationIndex] ?? 3;
    this.distSmooth = this.restDist;

    this.colFromIdx = this.formationIndex;
    this.colToIdx = this.formationIndex;

    const zeroVel = new Float32Array(this.particleCount * 4);
    this.posRT = [this.createSimRT(firstPos), this.createSimRT(firstPos)];
    this.velRT = [this.createSimRT(zeroVel), this.createSimRT(zeroVel)];
    this.fromPosRT = this.createSimRT(firstPos);
    this.metricRT = this.createRT(1, 1, gl.RGBA8, gl.UNSIGNED_BYTE, gl.NEAREST);

    // star field
    this.initStars();

    // clean bind
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
  }

  private initStars(): void {
    const gl = this.gl!;
    const compact = window.innerWidth <= 860;
    this.starCount = compact ? 900 : 1500;
    const data = new Float32Array(this.starCount * 9);
    const rng = mulberry32(7731);
    for (let i = 0; i < this.starCount; i++) {
      const u = rng() * 2 - 1;
      const phi = rng() * TAU;
      const sq = Math.sqrt(1 - u * u);
      const r = 30 + rng() * 24;
      const i9 = i * 9;
      data[i9] = Math.cos(phi) * sq * r;
      data[i9 + 1] = u * r * 0.86;
      data[i9 + 2] = Math.sin(phi) * sq * r;
      const warmPick = rng();
      const cr = 0.62 + warmPick * 0.36;
      const cg = 0.74 + warmPick * 0.14;
      const cb = 1.0 - warmPick * 0.26;
      data[i9 + 3] = Math.pow(cr, 2.2) * 0.85;
      data[i9 + 4] = Math.pow(cg, 2.2) * 0.85;
      data[i9 + 5] = Math.pow(cb, 2.2) * 0.85;
      data[i9 + 6] = 0.35 + Math.pow(rng(), 2.2) * 1.25;
      data[i9 + 7] = 1.2 + Math.pow(rng(), 2.0) * 2.6;
      data[i9 + 8] = rng();
    }
    const vao = gl.createVertexArray();
    const buf = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const stride = 36;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
    gl.bindVertexArray(null);
    this.starVao = vao;
    this.starBuf = buf;
  }

  private createDataTex(w: number, h: number, data: Float32Array): WebGLTexture {
    const gl = this.gl!;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const payload: Float32Array | Uint16Array = this.simType === gl.FLOAT ? data : floatToHalfArray(data);
    gl.texImage2D(gl.TEXTURE_2D, 0, this.simFmt, w, h, 0, gl.RGBA, this.simType, payload);
    return tex;
  }

  private createSimRT(data: Float32Array): RT {
    const gl = this.gl!;
    const tex = this.createDataTex(this.simW, this.simH, data);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { fbo, tex, w: this.simW, h: this.simH };
  }

  private createRT(w: number, h: number, internalFormat: number, type: number, filter: number): RT {
    const gl = this.gl!;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, gl.RGBA, type, null);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { fbo, tex, w, h };
  }

  private showFallback(msg: string): void {
    this.gl = null;
    if (!this.root) return;
    const el = document.createElement('div');
    el.className = 'pf-fallback';
    el.textContent = msg;
    this.root.appendChild(el);
  }

  public unmount(): void {
    const gl = this.gl;
    if (gl) {
      const progs = [
        this.progSimVel,
        this.progSimPos,
        this.progCopy,
        this.progMetrics,
        this.progBackdrop,
        this.progStar,
        this.progParticle,
        this.progCore,
        this.progShock,
        this.progDown,
        this.progUp,
        this.progStreak,
        this.progComposite,
      ];
      for (const p of progs) {
        if (p?.prog) gl.deleteProgram(p.prog);
      }
      const rts = [
        ...this.posRT,
        ...this.velRT,
        this.fromPosRT,
        this.metricRT,
        this.rtScene,
        this.rtHalf,
        this.rtQuarter,
        this.rtEighth,
        this.rtSixteenth,
        this.rtStreakA,
        this.rtStreakB,
      ];
      for (const rt of rts) {
        if (!rt) continue;
        gl.deleteFramebuffer(rt.fbo);
        gl.deleteTexture(rt.tex);
      }
      for (const tex of [this.seedTex, ...this.formPosTex, ...this.formColTex]) {
        if (tex) gl.deleteTexture(tex);
      }
      if (this.starVao) gl.deleteVertexArray(this.starVao);
      if (this.starBuf) gl.deleteBuffer(this.starBuf);
      if (this.emptyVao) gl.deleteVertexArray(this.emptyVao);
    }
    this.gl = null;
    this.root?.remove();
    this.root = null;
    this.canvas = null;
    this.emptyVao = null;
    this.seedTex = null;
    this.formPosTex = [];
    this.formColTex = [];
    this.posRT = [];
    this.velRT = [];
    this.fromPosRT = null;
    this.metricRT = null;
    this.rtScene = null;
    this.rtHalf = null;
    this.rtQuarter = null;
    this.rtEighth = null;
    this.rtSixteenth = null;
    this.rtStreakA = null;
    this.rtStreakB = null;
    this.starVao = null;
    this.starBuf = null;
    this.formMeanR = [];
    this.dockButtons = [];
    this.missionEl = null;
    this.elLvl = null;
    this.elTime = null;
    this.elScoreNum = null;
    this.elCombo = null;
    this.elFill = null;
    this.elBand = null;
    this.elCrit = null;
    this.elNum = null;
    this.elHoldFill = null;
    this.elHint = null;
    this.elPop = null;
  }

  public resize(width: number, height: number): void {
    const gl = this.gl;
    if (!gl || !this.canvas) return;
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    const compact = w <= 860;
    const dpr = Math.min(window.devicePixelRatio || 1, compact ? 1.25 : 1.5);
    let rw = Math.max(2, Math.round(w * dpr));
    let rh = Math.max(2, Math.round(h * dpr));
    const maxDim = compact ? 1400 : 2100;
    const big = Math.max(rw, rh);
    if (big > maxDim) {
      const s = maxDim / big;
      rw = Math.max(2, Math.round(rw * s));
      rh = Math.max(2, Math.round(rh * s));
    }
    this.rw = rw;
    this.rh = rh;
    if (this.canvas.width !== rw) this.canvas.width = rw;
    if (this.canvas.height !== rh) this.canvas.height = rh;

    const aspect = w / h;
    const fov = (46 * Math.PI) / 180;
    const tanHalf = Math.tan(fov / 2);
    const short = h < 520;
    const frameH = short ? 6.0 : this.frameH;
    const frameW = short ? 6.4 : this.frameW;
    this.shiftY = short ? 0.25 : this.frameH * 0.104;
    let camZ = frameH / tanHalf;
    camZ = Math.max(camZ, frameW / (tanHalf * Math.max(0.24, aspect)));
    camZ = Math.min(camZ, 42);
    this.focal = (0.5 * rh) / tanHalf;
    this.halfH = tanHalf * camZ;
    this.halfW = this.halfH * aspect;
    this.starPixelScale = clamp(rh / 800, 0.75, 1.7);
    this.viewProj = matMul(matPerspective(fov, aspect, 0.5, 140), matTranslate(0, this.shiftY, -camZ));

    this.disposePostTargets();
    if (!this.rtScene) {
      this.rtScene = this.createRT(rw, rh, this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      const hw = (n: number): number => Math.max(1, Math.ceil(n / 2));
      this.rtHalf = this.createRT(hw(rw), hw(rh), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      this.rtQuarter = this.createRT(hw(hw(rw)), hw(hw(rh)), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      this.rtEighth = this.createRT(hw(hw(hw(rw))), hw(hw(hw(rh))), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      this.rtSixteenth = this.createRT(hw(hw(hw(hw(rw)))), hw(hw(hw(hw(rh)))), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      this.rtStreakA = this.createRT(hw(hw(rw)), hw(hw(rh)), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      this.rtStreakB = this.createRT(hw(hw(rw)), hw(hw(rh)), this.sceneFmt, gl.HALF_FLOAT, gl.LINEAR);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
  }

  private disposePostTargets(): void {
    const gl = this.gl;
    if (!gl) return;
    const list = [this.rtScene, this.rtHalf, this.rtQuarter, this.rtEighth, this.rtSixteenth, this.rtStreakA, this.rtStreakB];
    for (const rt of list) {
      if (!rt) continue;
      gl.deleteFramebuffer(rt.fbo);
      gl.deleteTexture(rt.tex);
    }
    this.rtScene = null;
    this.rtHalf = null;
    this.rtQuarter = null;
    this.rtEighth = null;
    this.rtSixteenth = null;
    this.rtStreakA = null;
    this.rtStreakB = null;
  }

  // -------------------------------------------------------------------------
  // Gameplay
  // -------------------------------------------------------------------------

  private loadBest(): number {
    try {
      const raw = window.localStorage.getItem(BEST_KEY);
      const n = raw ? parseInt(raw, 10) : 0;
      return Number.isFinite(n) && n > 0 ? n : 0;
    } catch {
      return 0;
    }
  }

  private saveBest(): void {
    try {
      window.localStorage.setItem(BEST_KEY, String(this.best));
    } catch {
      // storage unavailable (private mode) — ignore
    }
  }

  private configStage(): void {
    const t = clamp((this.stage - 1) / 9, 0, 1);
    const center = 0.4 + Math.random() * 0.26;
    const half = 0.185 - 0.08 * t;
    const lo = Math.max(0.08, center - half);
    const hi = Math.min(0.9, center + half);
    const crit = Math.min(0.93, hi + 0.13);
    const holdNeed = 0.72 - 0.2 * t;
    const time = 26 - 8 * t;
    this.cfg = { lo, hi, crit, holdNeed, time };
    this.timeLeft = time;
    this.hold = 0;
    this.critical = 0;
  }

  private resetGame(): void {
    if (!this.gl) return;
    this.stage = 1;
    this.score = 0;
    this.streak = 0;
    this.state = 'run';
    this.transT = 0;
    this.began = false;
    this.hold = 0;
    this.critical = 0;
    this.alarmOn = false;
    this.pull = 0;
    this.push = 0;
    this.meltdownLock = 0;
    this.charge = 0;
    this.restDist = this.formMeanR[this.formationIndex] ?? 3;
    this.distSmooth = this.restDist;
    this.configStage();
    this.popup = { text: '系统重置 · 重新校准', kind: 'info', until: this.simTime + 1.4 };
    soundSynth.playPinchRelease();
  }

  private pop(text: string, kind: string): void {
    this.popup = { text, kind, until: this.simTime + 1.5 };
  }

  private triggerShock(strength: number, dur: number): void {
    this.shock.active = true;
    this.shock.age = 0;
    this.shock.dur = dur;
    this.shock.strength = strength;
    this.shock.world = [this.curWorldHand[0], this.curWorldHand[1], 0.2];
    this.shock.local = [this.curLocalHand[0], this.curLocalHand[1], this.curLocalHand[2]];
  }

  private ignite(): void {
    const cfg = this.cfg;
    const center = (cfg.lo + cfg.hi) / 2;
    const half = Math.max(0.01, (cfg.hi - cfg.lo) / 2);
    const precision = clamp(1 - Math.abs(this.charge - center) / half, 0, 1);
    const combo = 1 + Math.min(this.streak, 8) * 0.25;
    const perfect = precision >= 0.78;
    const base =
      100 +
      this.stage * 20 +
      Math.round(precision * 110) +
      (perfect ? 60 : 0) +
      Math.round(Math.max(0, this.timeLeft) * 3);
    const gain = Math.round(base * combo);
    this.score += gain;
    this.streak = Math.min(9, this.streak + 1);
    if (this.score > this.best) {
      this.best = this.score;
      this.saveBest();
    }
    this.flash = 1;
    this.flashCol = [1.0, 0.78, 0.5];
    this.triggerShock(46, 0.98);
    this.push = 1;
    this.pull = 0;
    this.state = 'ignite';
    this.transT = 0;
    this.hold = cfg.holdNeed;
    this.critical = 0;
    this.alarmOn = false;
    this.pop(`点火成功 +${gain}${perfect ? ' · 完美约束' : ''}`, perfect ? 'perfect' : 'ignite');
    soundSynth.playIgnite();
  }

  private meltdown(): void {
    this.streak = 0;
    this.hold = 0;
    this.critical = 0;
    this.alarmOn = false;
    this.timeLeft = Math.max(0, this.timeLeft - 3);
    this.meltdownLock = 0.95;
    this.pull = 0;
    this.push = 1;
    this.flash = 0.8;
    this.flashCol = [1.0, 0.24, 0.16];
    this.triggerShock(30, 0.82);
    this.pop('核心失稳 · 泄压 -3s', 'meltdown');
    soundSynth.playMeltdown();
  }

  private timeUp(): void {
    this.streak = 0;
    this.hold = 0;
    this.critical = 0;
    this.alarmOn = false;
    this.state = 'timeout';
    this.transT = 0;
    this.pop('超时 · 核心冷却', 'timeout');
    soundSynth.playPinchRelease();
  }

  private nextStage(): void {
    this.stage += 1;
    this.configStage();
    this.state = 'run';
    this.transT = 0;
    this.began = false;
    this.alarmOn = false;
    this.meltdownLock = 0;
  }

  private tiltBase(): number {
    return FORMATIONS[this.formationIndex].tilt;
  }

  private selectFormation(idx: number): void {
    const len = FORMATIONS.length;
    const next = ((idx % len) + len) % len;
    if (next === this.formationIndex) return;
    if (!this.gl) {
      this.formationIndex = next;
      this.dockButtons.forEach((b, i) => b.classList.toggle('active', i === next));
      return;
    }
    this.copyPosToFrom();
    this.colFromIdx = this.colToIdx;
    this.formationIndex = next;
    this.colToIdx = next;
    this.morphT = 0;
    this.restDist = this.formMeanR[next] ?? this.restDist;
    this.distSmooth = this.restDist;
    this.charge = 0;
    this.hold = 0;
    this.triggerShock(15, 0.85);
    const tint = FORMATIONS[next].tintB;
    this.flash = Math.max(this.flash, 0.32);
    this.flashCol = [tint[0] * 1.4 + 0.15, tint[1] * 1.4 + 0.15, tint[2] * 1.4 + 0.15];
    this.dockButtons.forEach((b, i) => b.classList.toggle('active', i === next));
    soundSynth.playModeSwitch();
  }

  // -------------------------------------------------------------------------
  // Frame update
  // -------------------------------------------------------------------------

  public update(frame: HandFrame): void {
    if (!this.gl) return;
    const dt = clamp(frame.dt || 0.016, 0.001, 0.033);
    const nowMs = frame.timestamp;
    this.simTime += dt;
    this.reveal = Math.min(1, this.reveal + dt * 1.6);

    const primary = frame.hands[0];
    const handActive = !!primary;
    // Analog squeeze: hand openness (0 = tight fist, 1 = wide open) is mapped to a continuous
    // constraint throttle so players can hold the reactor inside the target band by half-closing.
    let squeeze = 0;
    let isPalm = false;
    let isPinch = false;
    let wx = 0;
    let wy = 0;
    if (primary) {
      isPalm = primary.gesture === 'OPEN_PALM';
      isPinch = primary.isPinching || primary.gesture === 'PINCH';
      squeeze = clamp((0.84 - primary.openness) / 0.66, 0, 1);
      wx = (primary.palmCenter.x - 0.5) * 2 * this.halfW * 0.94;
      wy = -(primary.palmCenter.y - 0.5) * 2 * this.halfH * 0.94 - this.shiftY;

      if (primary.gesture === 'VICTORY' && nowMs - this.lastVictorySwitch > 1200) {
        this.lastVictorySwitch = nowMs;
        this.selectFormation(this.formationIndex + 1);
      }

      if (isPinch) {
        if (this.prevPinch) {
          const dx = primary.cursor.x - this.prevPinch.x;
          const dy = primary.cursor.y - this.prevPinch.y;
          this.rotY += dx * 5.2;
          this.rotX = clamp(this.rotX + dy * 4.0, -1.1, 1.1);
          this.spinY = clamp(dx * 42, -5, 5);
        }
        this.prevPinch = { x: primary.cursor.x, y: primary.cursor.y };
      } else {
        this.prevPinch = null;
        const idleTilt = this.tiltBase() + clamp((primary.palmCenter.y - 0.5) * 0.8, -0.4, 0.5);
        this.rotX += (idleTilt - this.rotX) * Math.min(1, dt * 2.2);
        this.rotY += dt * (0.16 + this.spinY);
        this.spinY *= Math.exp(-dt * 2.2);
      }
    } else {
      this.prevPinch = null;
      this.rotX += (this.tiltBase() - this.rotX) * Math.min(1, dt * 1.4);
      this.rotY += dt * 0.14;
      this.spinY *= Math.exp(-dt * 2.0);
    }

    if (frame.hands.length >= 2 && frame.dualHandDistance !== null) {
      this.targetScale = clamp(frame.dualHandDistance * 3.0, 0.55, 1.95);
    } else {
      this.targetScale += (1 - this.targetScale) * Math.min(1, dt * 0.9);
    }
    this.curScale += (this.targetScale - this.curScale) * Math.min(1, dt * 6);

    this.model = matMul(matRotY(this.rotY), matMul(matRotX(this.rotX), matScale(this.curScale)));
    const invModel = matInvert(this.model);
    this.starModel = matMul(matRotY(this.rotY * 0.18 + 0.4), matRotX(0.18));

    if (handActive) {
      this.curWorldHand = [wx, wy, 0];
      this.curLocalHand = xformPoint(invModel, wx, wy, 0);
    } else {
      this.curWorldHand = [0, 0, 0];
      this.curLocalHand = [0, 0, 0];
    }
    this.curHandActive = handActive;

    // ---- hand forces ----
    if (this.meltdownLock > 0) this.meltdownLock = Math.max(0, this.meltdownLock - dt);
    const locked = this.meltdownLock > 0;
    const running = this.state === 'run';
    const wantPull = handActive && running && !locked && !isPinch;
    const pullTarget = wantPull ? squeeze : 0;
    const pushTarget = handActive && (isPalm || locked) ? 1 : 0;
    this.pull += (pullTarget - this.pull) * (1 - Math.exp(-dt * (pullTarget > this.pull ? 5.0 : 5.0)));
    this.push += (pushTarget - this.push) * (1 - Math.exp(-dt * (pushTarget > this.push ? 5.0 : 3.4)));

    if (this.morphT < 1) this.morphT = Math.min(1, this.morphT + dt / 1.45);
    if (this.shock.age < 1) {
      this.shock.age = Math.min(1, this.shock.age + dt / this.shock.dur);
      if (this.shock.age >= 1) this.shock.active = false;
    }
    this.flash *= Math.exp(-dt * 4.2);
    const alertTarget = this.critical > 0 || locked ? 1 : 0;
    this.alert += (alertTarget - this.alert) * Math.min(1, dt * 6);

    const tintT = smoothstep(0, 1, this.morphT);
    const fa = FORMATIONS[this.colFromIdx];
    const fb = FORMATIONS[this.colToIdx];
    this.tintA = lerpRGB(fa.tintA, fb.tintA, tintT);
    this.tintB = lerpRGB(fa.tintB, fb.tintB, tintT);

    // ---- simulate ----
    this.stepSim(dt);
    this.runMetrics();
    const bytes = this.metricBytes;
    this.distMean = ((bytes[0] + bytes[1] / 255) / 255) * 10;
    this.energy = bytes[2] / 255;
    this.distSmooth += (this.distMean - this.distSmooth) * (1 - Math.exp(-dt * 18));

    if (this.pull < 0.04 && this.push < 0.04 && this.morphT >= 1 && this.energy < 0.09) {
      // keep the reference radius anchored to the formation's rest radius (no drift from post-blast relaxation)
      this.restDist = this.formMeanR[this.formationIndex] ?? this.restDist;
    }
    const compact = 1 - this.distSmooth / Math.max(0.4, this.restDist);
    this.charge = clamp(compact / PULL_GAIN, 0, 1);

    this.updateGame(dt, handActive);

    // ---- render ----
    this.renderScene();
    this.postProcess();

    this.syncHud(nowMs);
  }

  private updateGame(dt: number, handActive: boolean): void {
    const cfg = this.cfg;
    if (this.state === 'run') {
      if (!this.began && handActive && this.pull > 0.22) this.began = true;
      if (this.began && handActive) this.timeLeft = Math.max(0, this.timeLeft - dt);
      if (this.began && this.timeLeft <= 0) {
        this.timeUp();
      } else {
        const inBand = this.charge >= cfg.lo && this.charge <= cfg.hi;
        if (inBand) {
          this.hold = Math.min(cfg.holdNeed, this.hold + dt);
          if (this.hold >= cfg.holdNeed && this.began) this.ignite();
        } else {
          this.hold = Math.max(0, this.hold - dt * 0.9);
        }
        if (this.state === 'run') {
          if (this.began && this.charge > cfg.crit) {
            this.critical += dt;
            if (!this.alarmOn) {
              this.alarmOn = true;
              soundSynth.playAlarm();
            }
            if (this.critical > 1.0) this.meltdown();
          } else {
            this.critical = Math.max(0, this.critical - dt * 2.2);
            if (this.critical <= 0.01) this.alarmOn = false;
          }
        }
      }
    } else {
      this.transT += dt;
      if (this.transT >= (this.state === 'ignite' ? 1.35 : 1.0)) this.nextStage();
    }
  }

  // -------------------------------------------------------------------------
  // GPGPU
  // -------------------------------------------------------------------------

  private copyPosToFrom(): void {
    const gl = this.gl!;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.emptyVao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fromPosRT!.fbo);
    gl.viewport(0, 0, this.simW, this.simH);
    const p = this.progCopy;
    p.use();
    p.tex('uSrc', 0, this.posRT[this.posIdx].tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private stepSim(dt: number): void {
    const gl = this.gl!;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.emptyVao);
    gl.viewport(0, 0, this.simW, this.simH);
    const readPos = this.posRT[this.posIdx];
    const readVel = this.velRT[this.posIdx];
    const writePos = this.posRT[1 - this.posIdx];
    const writeVel = this.velRT[1 - this.posIdx];

    let p = this.progSimVel;
    p.use();
    gl.bindFramebuffer(gl.FRAMEBUFFER, writeVel.fbo);
    p.tex('uPos', 0, readPos.tex);
    p.tex('uVel', 1, readVel.tex);
    p.tex('uSeed', 2, this.seedTex);
    p.tex('uFrom', 3, this.fromPosRT!.tex);
    p.tex('uTo', 4, this.formPosTex[this.colToIdx]);
    p.f('uDt', dt);
    p.f('uTime', this.simTime);
    p.f('uMorph', this.morphT);
    p.f('uStiff', this.simStiff);
    p.f('uCurl', this.simCurl);
    p.f('uDamp', this.simDamp);
    p.f('uPull', this.pull * 0.5);
    p.f('uSwirl', 3.0 * this.pull);
    p.f('uPush', this.push);
    p.v3('uHand', this.curLocalHand[0], this.curLocalHand[1], this.curLocalHand[2]);
    const age = clamp(this.shock.age, 0, 1);
    p.v3('uShockC', this.shock.local[0], this.shock.local[1], this.shock.local[2]);
    p.f('uShockR', 0.4 + age * 11.5);
    p.f('uShockW', 0.85 + age * 1.8);
    p.f('uShockStr', this.shock.active ? Math.pow(1 - age, 2) * this.shock.strength : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    p = this.progSimPos;
    p.use();
    gl.bindFramebuffer(gl.FRAMEBUFFER, writePos.fbo);
    p.tex('uPos', 0, readPos.tex);
    p.tex('uVel', 1, writeVel.tex);
    p.f('uDt', dt);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    this.posIdx = 1 - this.posIdx;
  }

  private runMetrics(): void {
    const gl = this.gl!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.metricRT!.fbo);
    gl.viewport(0, 0, 1, 1);
    const p = this.progMetrics;
    p.use();
    p.tex('uPos', 0, this.posRT[this.posIdx].tex);
    p.tex('uVel', 1, this.velRT[this.posIdx].tex);
    p.i2('uSim', this.simW, this.simH);
    p.v3('uHand', this.curLocalHand[0], this.curLocalHand[1], this.curLocalHand[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.metricBytes);
  }

  // -------------------------------------------------------------------------
  // Rendering
  // -------------------------------------------------------------------------

  private renderScene(): void {
    const gl = this.gl!;
    const t = this.simTime;
    const scene = this.rtScene!;
    gl.bindVertexArray(this.emptyVao);

    // --- backdrop ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene.fbo);
    gl.viewport(0, 0, this.rw, this.rh);
    gl.disable(gl.BLEND);
    let p = this.progBackdrop;
    p.use();
    p.v2('uRes', this.rw, this.rh);
    p.f('uTime', t);
    p.v3('uTintA', this.tintA[0], this.tintA[1], this.tintA[2]);
    p.v3('uTintB', this.tintB[0], this.tintB[1], this.tintB[2]);
    p.f('uReveal', smoothstep(0, 1, this.reveal));
    p.f('uAlert', this.alert);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    // --- star field ---
    if (this.starVao) {
      p = this.progStar;
      p.use();
      p.m4('uViewProj', this.viewProj);
      p.m4('uStarModel', this.starModel);
      p.f('uTime', t);
      p.f('uPixelScale', this.starPixelScale);
      gl.bindVertexArray(this.starVao);
      gl.drawArrays(gl.POINTS, 0, this.starCount);
      gl.bindVertexArray(this.emptyVao);
    }

    // --- particles ---
    const heat = clamp(this.flash * 0.3 + this.charge * 0.22, 0, 1.0);
    p = this.progParticle;
    p.use();
    p.m4('uViewProj', this.viewProj);
    p.m4('uModel', this.model);
    p.v2('uSim', this.simW, this.simH);
    p.v2('uRes', this.rw, this.rh);
    p.f('uTime', t);
    p.f('uMorph', this.morphT);
    p.f('uFocal', this.focal);
    p.f('uSizeWorld', 0.04 * (1 - 0.2 * this.charge));
    p.f('uBright', (this.tuneBright + this.flash * 0.25) * (1 - 0.3 * this.charge));
    p.f('uHeat', heat);
    p.f('uPull', this.pull);
    p.tex('uPos', 0, this.posRT[this.posIdx].tex);
    p.tex('uVel', 1, this.velRT[this.posIdx].tex);
    p.tex('uSeed', 2, this.seedTex);
    p.tex('uColFrom', 3, this.formColTex[this.colFromIdx]);
    p.tex('uColTo', 4, this.formColTex[this.colToIdx]);
    gl.drawArrays(gl.TRIANGLES, 0, this.particleCount * 6);

    // --- accretion core flare ---
    const coreWorld = this.curHandActive ? [this.curWorldHand[0], this.curWorldHand[1], 0.18] : [0, 0, 0.3];
    const coreI =
      (this.tuneCoreIdle + this.charge * 0.55 + this.pull * 0.3 + this.flash * 0.8 + this.energy * 0.25) *
      smoothstep(0, 1, this.reveal);
    const heatT = clamp(this.pull * 0.55 + this.charge * 0.5, 0, 1);
    let hot: RGB = lerpRGB([1.0, 0.9, 0.78], [1.0, 0.58, 0.28], heatT);
    if (this.alert > 0.01) hot = lerpRGB(hot, [1.0, 0.26, 0.2], this.alert * 0.75);
    const tint = lerpRGB(this.tintA, this.tintB, 0.5);
    p = this.progCore;
    p.use();
    p.m4('uViewProj', this.viewProj);
    p.v3('uCenter', coreWorld[0], coreWorld[1], coreWorld[2]);
    p.f('uHalf', 1.9 * (0.82 + Math.min(1.2, coreI) * 0.3) * this.curScale);
    p.f('uTime', t);
    p.f('uIntensity', coreI);
    p.v3('uTint', tint[0] * 1.4, tint[1] * 1.4, tint[2] * 1.4);
    p.v3('uHot', hot[0], hot[1], hot[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // --- shock ring ---
    if (this.shock.age < 1) {
      const u = clamp(this.shock.age, 0, 1);
      const waveR = (0.5 + u * 10.5) * this.curScale;
      const inten = Math.pow(1 - u, 1.8) * this.shock.strength * 0.075;
      p = this.progShock;
      p.use();
      p.m4('uViewProj', this.viewProj);
      p.v3('uCenter', this.shock.world[0], this.shock.world[1], this.shock.world[2]);
      p.f('uHalf', waveR / 0.62);
      p.f('uIntensity', inten);
      p.v3('uTint', tint[0] * 1.5, tint[1] * 1.5, tint[2] * 1.5);
      p.v3('uHot', hot[0], hot[1], hot[2]);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  private postProcess(): void {
    const gl = this.gl!;
    const t = this.simTime;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.emptyVao);

    const down = (dst: RT, src: RT, threshold: number): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      const p = this.progDown;
      p.use();
      p.tex('uTex', 0, src.tex);
      p.v2('uTexel', 0.5 / src.w, 0.5 / src.h);
      p.f('uThreshold', threshold);
      p.f('uKnee', 0.3);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    down(this.rtHalf!, this.rtScene!, this.tuneThreshold);
    down(this.rtQuarter!, this.rtHalf!, -1);
    down(this.rtEighth!, this.rtQuarter!, -1);
    down(this.rtSixteenth!, this.rtEighth!, -1);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    const up = (dst: RT, src: RT): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      const p = this.progUp;
      p.use();
      p.tex('uTex', 0, src.tex);
      p.v2('uTexel', 1 / src.w, 1 / src.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    up(this.rtEighth!, this.rtSixteenth!);
    up(this.rtQuarter!, this.rtEighth!);
    up(this.rtHalf!, this.rtQuarter!);
    gl.disable(gl.BLEND);

    const streak = (dst: RT, src: RT, spread: number, atten: number): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      const p = this.progStreak;
      p.use();
      p.tex('uTex', 0, src.tex);
      p.v2('uTexel', 1 / src.w, 1 / src.h);
      p.f('uSpread', spread);
      p.f('uAtten', atten);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    streak(this.rtStreakA!, this.rtQuarter!, 5.0, 0.8);
    streak(this.rtStreakB!, this.rtStreakA!, 11.0, 0.86);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.rw, this.rh);
    const pc = this.progComposite;
    pc.use();
    pc.tex('uScene', 0, this.rtScene!.tex);
    pc.tex('uBloom', 1, this.rtHalf!.tex);
    pc.tex('uStreak', 2, this.rtStreakB!.tex);
    pc.v2('uRes', this.rw, this.rh);
    pc.f('uTime', t);
    pc.f('uCA', 1.0);
    pc.f('uBloomI', this.tuneBloomI);
    pc.f('uStreakI', this.tuneStreakI);
    pc.f('uVignette', 0.52);
    pc.f('uGrain', 0.85);
    pc.f('uExposure', this.tuneExposure);
    pc.f('uFlash', this.flash);
    pc.f('uAlert', this.alert);
    pc.v3('uTint', 0.42 + this.tintB[0] * 0.9, 0.72 + this.tintB[1] * 0.5, 1.0);
    pc.v3('uFlashCol', this.flashCol[0], this.flashCol[1], this.flashCol[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // -------------------------------------------------------------------------
  // HUD
  // -------------------------------------------------------------------------

  private syncHud(nowMs: number, force = false): void {
    if (!this.elLvl || !this.missionEl) return;
    if (!force && nowMs - this.lastHudMs < 70 && nowMs > 0) return;
    this.lastHudMs = nowMs;
    const cfg = this.cfg;
    const keys = this.hudKey;

    const bandKey = `${cfg.lo.toFixed(3)}|${cfg.hi.toFixed(3)}|${cfg.crit.toFixed(3)}`;
    if (keys.band !== bandKey) {
      keys.band = bandKey;
      if (this.elBand) {
        this.elBand.style.left = `${(cfg.lo * 100).toFixed(2)}%`;
        this.elBand.style.width = `${((cfg.hi - cfg.lo) * 100).toFixed(2)}%`;
      }
      if (this.elCrit) this.elCrit.style.left = `${(cfg.crit * 100).toFixed(2)}%`;
    }

    const lvlText = `LVL ${String(this.stage).padStart(2, '0')}`;
    if (keys.lvl !== lvlText) {
      keys.lvl = lvlText;
      this.elLvl.textContent = lvlText;
    }
    const timeText = `${this.timeLeft.toFixed(1)}s`;
    if (keys.time !== timeText) {
      keys.time = timeText;
      if (this.elTime) this.elTime.textContent = timeText;
    }
    const scoreKey = `${this.score}|${this.streak}`;
    if (keys.score !== scoreKey) {
      keys.score = scoreKey;
      if (this.elScoreNum) this.elScoreNum.textContent = String(this.score);
      if (this.elCombo) this.elCombo.textContent = `×${(1 + Math.min(this.streak, 8) * 0.25).toFixed(2)}`;
    }
    const fillKey = `${Math.round(this.charge * 100)}`;
    if (keys.fill !== fillKey) {
      keys.fill = fillKey;
      if (this.elFill) this.elFill.style.width = `${(this.charge * 100).toFixed(1)}%`;
      if (this.elNum) this.elNum.textContent = `${fillKey}%`;
    }
    const holdKey = `${Math.round(clamp(this.hold / cfg.holdNeed, 0, 1) * 100)}`;
    if (keys.hold !== holdKey) {
      keys.hold = holdKey;
      if (this.elHoldFill) this.elHoldFill.style.width = `${holdKey}%`;
    }

    const inBand = this.state === 'run' && this.charge >= cfg.lo && this.charge <= cfg.hi;
    const cls = ['pf-mission'];
    if (inBand) cls.push('in-band');
    if (this.state === 'run' && this.began && this.charge > cfg.crit) cls.push('critical');
    if (this.state === 'ignite') cls.push('igniting');
    if (this.state === 'timeout') cls.push('timeout');
    if (this.meltdownLock > 0) cls.push('meltdown');
    const clsKey = cls.join(' ');
    if (keys.cls !== clsKey) {
      keys.cls = clsKey;
      this.missionEl.className = clsKey;
    }

    let hint = '半握拳调节约束度 · 将光带停在靶区内并保持稳定点火';
    if (this.state === 'ignite') hint = '点火成功 · 核心共振输出，准备下一关…';
    else if (this.state === 'timeout') hint = '超时 · 核心冷却中，重新校准…';
    else if (this.meltdownLock > 0) hint = '核心失稳 · 自动泄压中…';
    else if (this.began && this.charge > cfg.crit) hint = '临界过载！张开手掌或松开拳头快速泄压';
    else if (inBand && this.hold > 0) hint = `约束稳定中 ${Math.round(clamp(this.hold / cfg.holdNeed, 0, 1) * 100)}% · 保持住`;
    else if (!this.began) hint = '半握拳开始约束 · 越握紧约束度越高';
    else hint = '半握拳加压 / 松开放压 · 让约束度停留在靶区内';
    if (keys.hint !== hint) {
      keys.hint = hint;
      if (this.elHint) this.elHint.textContent = hint;
    }

    const showPop = this.simTime < this.popup.until;
    const popKey = `${showPop ? this.popup.kind : ''}|${showPop ? this.popup.text : ''}`;
    if (keys.pop !== popKey) {
      keys.pop = popKey;
      if (this.elPop) {
        this.elPop.className = showPop ? `pf-pop show ${this.popup.kind}` : 'pf-pop';
        this.elPop.textContent = showPop ? this.popup.text : '';
      }
    }
  }

  private lastHudMs = -1e9;

  // -------------------------------------------------------------------------
  // Module API
  // -------------------------------------------------------------------------

  public getGuide(): GestureGuideItem[] {
    return [
      { gesture: '半握拳', action: '按握紧程度无级调节引力强度，将约束度推进并稳定在靶区内；全握会冲进红色临界区导致失稳泄压' },
      { gesture: '张开手掌', action: '斥力场快速泄压，拉低约束度并解除过载警报' },
      { gesture: '捏合拖拽', action: '抓取并 360° 旋转 3D 粒子场' },
      { gesture: '剪刀手', action: '切换下一个 3D 粒子形态（跃迁重构）' },
      { gesture: '双手开合', action: '双手拉远放大、靠拢缩小整个星场' },
    ];
  }

  public getTelemetry(): TelemetryItem[] {
    const combo = 1 + Math.min(this.streak, 8) * 0.25;
    return [
      { label: '当前形态', value: FORMATIONS[this.formationIndex].code },
      { label: '粒子数量', value: String(this.particleCount) },
      { label: '锻造关卡', value: `LVL ${String(this.stage).padStart(2, '0')}` },
      { label: '约束度', value: `${Math.round(this.charge * 100)}%` },
      { label: '得分 / 最高', value: `${this.score} / ${this.best}` },
      { label: '连击倍率', value: `×${combo.toFixed(2)}` },
    ];
  }
}

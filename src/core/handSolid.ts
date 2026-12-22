import { GESTURE_META, type GestureType, type HandFrame, type TrackedHand } from '../types/hand';
import { buildHandOutline, type HandOutlineResult } from './handOutline';
import { HandParticles, type ParticleCtx, type Pt } from './handParticles';
import {
  ATMO_FS,
  BACK_FS,
  BLOOM_DOWN_FS,
  BLOOM_UP_FS,
  BODY_FS,
  COMPOSITE_FS,
  ENERGY_FS,
  FULLSCREEN_VS,
  PARTICLE_FS,
  PARTICLE_VS,
  STREAK_FS,
} from './handFxShaders';

/**
 * Cinematic holographic hand renderer (WebGL2).
 *
 * Geometry still comes from the approved 2D silhouette (`buildHandOutline`), rasterised into a
 * mask and converted to an exact signed distance field (EDT). The SDF feeds an SDF-inflated 3D
 * body plus every energy layer. Everything is composited in HDR with a film-style post chain:
 *
 *   scene (HDR RGBA16F):  ATMO -> BACK -> BODY -> ENERGY -> PARTICLES (additive)
 *   post:                 bright-pass -> 4-level bloom -> anamorphic streak -> composite
 *                         (barrel + chromatic aberration + vignette + ACES + grade + grain + glitch)
 *
 * Per-hand state machine drives entrance materialisation, gesture-switch shockwaves, idle
 * glitches, smoothed accent colour and the CPU particle pool.
 */

const MASK_SCALE = 0.72;
const MAX_INSTANCES = 3200;
const REVEAL_MS = 680;
const FOLD_LIMIT = 1.05;

/** Post / grading tunables in one place. */
const POST = {
  threshold: 0.62,
  knee: 0.30,
  bloom: 0.42,
  streak: 0.14,
  exposure: 1.0,
  ca: 1.0,
  vignette: 0.55,
  grain: 0.85,
};

const TIP_INDICES = [4, 8, 12, 16, 20];
const PALM_BONES: Array<[number, number]> = [
  [0, 1],
  [0, 5],
  [0, 9],
  [0, 13],
  [0, 17],
  [5, 9],
  [9, 13],
  [13, 17],
];
const CHAIN_JOINTS = [
  [1, 2, 3, 4],
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
];

// ---------------------------------------------------------------------------
// GL helpers
// ---------------------------------------------------------------------------

function compileShader(gl: WebGL2RenderingContext, type: number, src: string, label: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('Failed to create shader');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh) ?? 'unknown shader error';
    gl.deleteShader(sh);
    throw new Error(`Hand FX shader "${label}" compile failed: ${info}`);
  }
  return sh;
}

class ShaderProgram {
  readonly prog: WebGLProgram;
  private cache = new Map<string, WebGLUniformLocation | null>();

  constructor(
    private gl: WebGL2RenderingContext,
    vsSrc: string,
    fsSrc: string,
    label: string
  ) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc, `${label}.vs`);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc, `${label}.fs`);
    const prog = gl.createProgram();
    if (!prog) throw new Error('Failed to create shader program');
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(prog) ?? 'unknown link error';
      throw new Error(`Hand FX program "${label}" link failed: ${info}`);
    }
    this.prog = prog;
  }

  loc(name: string): WebGLUniformLocation | null {
    let v = this.cache.get(name);
    if (v === undefined) {
      v = this.gl.getUniformLocation(this.prog, name);
      this.cache.set(name, v);
    }
    return v;
  }
}

// ---------------------------------------------------------------------------
// Small math helpers
// ---------------------------------------------------------------------------

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(a: number, b: number, x: number): number {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

function hexToLinear(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full = clean.length === 3 ? clean.replace(/./g, (c) => c + c) : clean;
  const n = parseInt(full, 16);
  return [
    Math.pow(((n >> 16) & 255) / 255, 2.2),
    Math.pow(((n >> 8) & 255) / 255, 2.2),
    Math.pow((n & 255) / 255, 2.2),
  ];
}

function hashN(n: number): number {
  const s = Math.sin(n * 127.1) * 43758.5453;
  return s - Math.floor(s);
}

function bendAngle(a: Pt, b: Pt, c: Pt): number {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const l1 = Math.hypot(v1x, v1y) || 1;
  const l2 = Math.hypot(v2x, v2y) || 1;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
  return Math.PI - Math.acos(cos);
}

/** Mirrors handOutline's folded-finger rule so veins only follow visible bones. */
function visibleJointCount(P: Pt[], j: number[]): number {
  if (bendAngle(P[j[0]], P[j[1]], P[j[2]]) > FOLD_LIMIT) return 2;
  if (bendAngle(P[j[1]], P[j[2]], P[j[3]]) > FOLD_LIMIT) return 3;
  return 4;
}

// ---------------------------------------------------------------------------
// Exact Euclidean distance transform (Felzenszwalb & Huttenlocher)
// ---------------------------------------------------------------------------

function edt1d(f: Float32Array, n: number, d: Float32Array, v: Int32Array, z: Float32Array): void {
  const INF = 1e20;
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dq = q - v[k];
    d[q] = dq * dq + f[v[k]];
  }
}

const edtScratch = {
  f: new Float32Array(0),
  d: new Float32Array(0),
  v: new Int32Array(0),
  z: new Float32Array(0),
  tmp: new Float32Array(0),
};

function distanceTransform(feature: Uint8Array, gw: number, gh: number): Float32Array {
  const INF = 1e20;
  const maxN = Math.max(gw, gh);
  if (edtScratch.f.length < maxN) {
    edtScratch.f = new Float32Array(maxN);
    edtScratch.d = new Float32Array(maxN);
    edtScratch.v = new Int32Array(maxN);
    edtScratch.z = new Float32Array(maxN + 1);
  }
  if (edtScratch.tmp.length < gw * gh) edtScratch.tmp = new Float32Array(gw * gh);
  const { f, d, v, z, tmp } = edtScratch;
  const out = new Float32Array(gw * gh);

  for (let y = 0; y < gh; y++) {
    const row = y * gw;
    for (let x = 0; x < gw; x++) f[x] = feature[row + x] ? 0 : INF;
    edt1d(f, gw, d, v, z);
    for (let x = 0; x < gw; x++) tmp[row + x] = d[x];
  }
  for (let x = 0; x < gw; x++) {
    for (let y = 0; y < gh; y++) f[y] = tmp[y * gw + x];
    edt1d(f, gh, d, v, z);
    for (let y = 0; y < gh; y++) out[y * gw + x] = Math.sqrt(d[y]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Render targets / hand state
// ---------------------------------------------------------------------------

interface RT {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  w: number;
  h: number;
}

interface Geom {
  // SDF rect (CSS px)
  x0: number;
  y0: number;
  bw: number;
  bh: number;
  gw: number;
  gh: number;
  // Atmosphere / energy rect (CSS px)
  ax0: number;
  ay0: number;
  abw: number;
  abh: number;
  palmRelX: number;
  palmRelY: number;
  atmoPalmX: number;
  atmoPalmY: number;
  scale: number;
}

interface HandState {
  firstSeen: number;
  lastSeen: number;
  gesture: GestureType;
  gestureChangedAt: number;
  pulse: number;
  beamI: number;
  prevX: number;
  prevY: number;
  hasPrev: boolean;
  velX: number;
  velY: number;
  accent: [number, number, number];
  seed: number;
  glitchNext: number;
  glitchStart: number;
  glitchDur: number;
  glitchOn: boolean;
  glitchValue: number;
  particles: HandParticles;
  bones: Float32Array;
  boneW: Float32Array;
  boneCount: number;
  tipPos: Float32Array;
  tipGlow: Float32Array;
  arcSeg: Float32Array;
  arcW: Float32Array;
}

interface Prepared {
  hand: TrackedHand;
  st: HandState;
  outline: HandOutlineResult;
  geom: Geom;
  particles: ParticleCtx;
  accent: [number, number, number];
  reveal: number;
  pulse: number;
  glitch: number;
  ring: [number, number, number, number];
  beamA: [number, number];
  beamB: [number, number];
  beamI: number;
  arcsActive: boolean;
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

export class HandSolidRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;

  private progAtmo: ShaderProgram;
  private progBack: ShaderProgram;
  private progBody: ShaderProgram;
  private progEnergy: ShaderProgram;
  private progParticle: ShaderProgram;
  private progDown: ShaderProgram;
  private progUp: ShaderProgram;
  private progStreak: ShaderProgram;
  private progComposite: ShaderProgram;

  private fsVao: WebGLVertexArrayObject | null = null;
  private partVao: WebGLVertexArrayObject | null = null;
  private partBuf: WebGLBuffer | null = null;
  private instData = new Float32Array(MAX_INSTANCES * 8);

  private sdfTex: WebGLTexture | null = null;

  private rtScene: RT | null = null;
  private rtHalf: RT | null = null;
  private rtQuarter: RT | null = null;
  private rtEighth: RT | null = null;
  private rtSixteenth: RT | null = null;
  private rtStreakA: RT | null = null;
  private rtStreakB: RT | null = null;
  private rtFormat: number;
  private rtType: number;

  private maskCanvas = document.createElement('canvas');
  private maskCtx: CanvasRenderingContext2D;
  private maskU8 = new Uint8Array(0);
  private featOut = new Uint8Array(0);
  private featIn = new Uint8Array(0);
  private sdF32 = new Float32Array(0);

  private width = 1;
  private height = 1;
  private rw = 1;
  private rh = 1;
  private devX = 1;
  private devY = 1;
  private time = 0;

  private states = new Map<number, HandState>();

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 is required for the hand FX renderer.');
    this.gl = gl;

    // HDR render targets need a float/half-float colour-buffer extension; fall back to RGBA8.
    const floatOk =
      !!gl.getExtension('EXT_color_buffer_float') || !!gl.getExtension('EXT_color_buffer_half_float');
    gl.getExtension('OES_texture_float_linear');
    this.rtFormat = floatOk ? gl.RGBA16F : gl.RGBA8;
    this.rtType = floatOk ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;

    this.progAtmo = new ShaderProgram(gl, FULLSCREEN_VS, ATMO_FS, 'atmo');
    this.progBack = new ShaderProgram(gl, FULLSCREEN_VS, BACK_FS, 'back');
    this.progBody = new ShaderProgram(gl, FULLSCREEN_VS, BODY_FS, 'body');
    this.progEnergy = new ShaderProgram(gl, FULLSCREEN_VS, ENERGY_FS, 'energy');
    this.progParticle = new ShaderProgram(gl, PARTICLE_VS, PARTICLE_FS, 'particle');
    this.progDown = new ShaderProgram(gl, FULLSCREEN_VS, BLOOM_DOWN_FS, 'bloomDown');
    this.progUp = new ShaderProgram(gl, FULLSCREEN_VS, BLOOM_UP_FS, 'bloomUp');
    this.progStreak = new ShaderProgram(gl, FULLSCREEN_VS, STREAK_FS, 'streak');
    this.progComposite = new ShaderProgram(gl, FULLSCREEN_VS, COMPOSITE_FS, 'composite');

    this.fsVao = gl.createVertexArray();

    // Particle instance buffer (stride 8 floats = 32 bytes)
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, this.instData.byteLength, gl.DYNAMIC_DRAW);
    const stride = 32;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 8);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 20);
    gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
    this.partVao = vao;
    this.partBuf = buf;

    // SDF texture (RG16F, linear, clamp)
    const tex = gl.createTexture();
    this.sdfTex = tex;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const mctx = this.maskCanvas.getContext('2d', { willReadFrequently: true });
    if (!mctx) throw new Error('Failed to create mask 2D context');
    this.maskCtx = mctx;
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  public resize(width: number, height: number): void {
    const W = Math.max(1, Math.round(width));
    const H = Math.max(1, Math.round(height));
    if (W === this.width && H === this.height && this.rtScene) return;
    this.width = W;
    this.height = H;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let rw = Math.max(2, Math.round(W * dpr));
    let rh = Math.max(2, Math.round(H * dpr));
    const maxDim = 2400;
    const k = Math.min(1, maxDim / Math.max(rw, rh));
    if (k < 1) {
      rw = Math.max(2, Math.round(rw * k));
      rh = Math.max(2, Math.round(rh * k));
    }
    this.rw = rw;
    this.rh = rh;
    this.devX = rw / W;
    this.devY = rh / H;
    this.canvas.width = rw;
    this.canvas.height = rh;
    this.canvas.style.width = `${W}px`;
    this.canvas.style.height = `${H}px`;

    this.disposeTargets();
    const gw = (n: number): number => Math.max(1, Math.ceil(n / 2));
    this.rtScene = this.createRT(rw, rh);
    this.rtHalf = this.createRT(gw(rw), gw(rh));
    this.rtQuarter = this.createRT(gw(gw(rw)), gw(gw(rh)));
    this.rtEighth = this.createRT(gw(gw(gw(rw))), gw(gw(gw(rh))));
    this.rtSixteenth = this.createRT(gw(gw(gw(gw(rw)))), gw(gw(gw(gw(rh)))));
    this.rtStreakA = this.createRT(gw(gw(rw)), gw(gw(rh)));
    this.rtStreakB = this.createRT(gw(gw(rw)), gw(gw(rh)));
  }

  public clear(): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.rw, this.rh);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  public render(frame: HandFrame): void {
    if (!this.rtScene) return;
    const gl = this.gl;
    const W = this.width;
    const H = this.height;
    const now = frame.timestamp;
    const dtSec = Math.min(0.05, Math.max(0.001, frame.dt || 0.016));
    this.time = now / 1000;

    for (const [id, st] of this.states) {
      if (now - st.lastSeen > 900) this.states.delete(id);
    }

    const prepared: Prepared[] = [];
    for (const hand of frame.hands) {
      const st = this.getState(hand, now);
      st.lastSeen = now;
      const outline = buildHandOutline(hand.landmarks, W, H);
      if (!outline || outline.points.length < 4) continue;
      const geom = this.computeGeometry(outline, hand, W, H);
      if (!geom) continue;

      const P = outline.joints;
      const palmX = hand.palmCenter.x * W;
      const palmY = hand.palmCenter.y * H;

      // ---- motion ----
      if (st.hasPrev) {
        const rawVx = (palmX - st.prevX) / dtSec;
        const rawVy = (palmY - st.prevY) / dtSec;
        st.velX += (rawVx - st.velX) * 0.35;
        st.velY += (rawVy - st.velY) * 0.35;
      } else {
        st.hasPrev = true;
        st.velX = 0;
        st.velY = 0;
      }
      st.prevX = palmX;
      st.prevY = palmY;

      // ---- gesture switch -> pulse + shockwave burst ----
      if (hand.gesture !== st.gesture) {
        if (now - st.gestureChangedAt > 120) {
          st.pulse = 1;
          st.gestureChangedAt = now;
          st.particles.burst({ x: palmX, y: palmY }, geom.scale);
        }
        st.gesture = hand.gesture;
      }
      st.pulse *= Math.exp(-dtSec * 3.4);
      if (st.pulse < 0.004) st.pulse = 0;

      // ---- entrance materialisation ----
      const rt = (now - st.firstSeen) / REVEAL_MS;
      const reveal = rt >= 1 ? 1 : 1 - Math.pow(1 - clamp(rt, 0, 1), 3);

      // ---- idle glitch ----
      if (st.glitchOn) {
        const gt = (now - st.glitchStart) / st.glitchDur;
        if (gt >= 1) {
          st.glitchOn = false;
          st.glitchValue = 0;
        } else {
          st.glitchValue = Math.sin(gt * Math.PI);
        }
      } else if (now >= st.glitchNext) {
        st.glitchStart = now;
        st.glitchDur = 90 + Math.random() * 140;
        st.glitchNext = now + 2200 + Math.random() * 4200;
        st.glitchOn = true;
      }
      const glitch = st.glitchValue;

      // ---- smoothed accent ----
      const target = hexToLinear(GESTURE_META[hand.gesture].color);
      const ak = 1 - Math.exp(-dtSec * 12);
      st.accent[0] += (target[0] - st.accent[0]) * ak;
      st.accent[1] += (target[1] - st.accent[1]) * ak;
      st.accent[2] += (target[2] - st.accent[2]) * ak;
      const pulse = st.pulse;
      const accent: [number, number, number] = [
        st.accent[0] + (0.82 - st.accent[0]) * 0.22 * pulse,
        st.accent[1] + (0.95 - st.accent[1]) * 0.22 * pulse,
        st.accent[2] + (1.0 - st.accent[2]) * 0.22 * pulse,
      ];

      // ---- particle context + simulation ----
      const dirOf = (mcp: Pt, tip: Pt): Pt => {
        const dx = tip.x - mcp.x;
        const dy = tip.y - mcp.y;
        const l = Math.hypot(dx, dy) || 1;
        return { x: dx / l, y: dy / l };
      };
      const pctx: ParticleCtx = {
        now,
        dt: dtSec,
        accent,
        scale: geom.scale,
        outline: outline.points,
        palm: { x: palmX, y: palmY },
        pinchMid: { x: (P[4].x + P[8].x) * 0.5, y: (P[4].y + P[8].y) * 0.5 },
        gesture: hand.gesture,
        thumbTip: P[4],
        indexTip: P[8],
        indexDir: dirOf(P[5], P[8]),
        middleTip: P[12],
        middleDir: dirOf(P[9], P[12]),
        thumbDir: dirOf(P[1], P[4]),
        handVel: { x: st.velX, y: st.velY },
        reveal,
      };
      st.particles.update(pctx);

      // ---- energy data (relative to the atmosphere rect origin) ----
      const ax0 = geom.ax0;
      const ay0 = geom.ay0;
      const rx = (q: Pt): Pt => ({ x: q.x - ax0, y: q.y - ay0 });

      // bones
      const bones = st.bones;
      const boneW = st.boneW;
      let bc = 0;
      const pushBone = (ia: number, ib: number, w: number): void => {
        if (bc >= 24) return;
        const a = P[ia];
        const b = P[ib];
        bones[bc * 4] = a.x - ax0;
        bones[bc * 4 + 1] = a.y - ay0;
        bones[bc * 4 + 2] = b.x - ax0;
        bones[bc * 4 + 3] = b.y - ay0;
        boneW[bc] = w;
        bc++;
      };
      for (const [ia, ib] of PALM_BONES) pushBone(ia, ib, 0.3);
      for (const chain of CHAIN_JOINTS) {
        const nJ = visibleJointCount(P, chain);
        for (let k = 0; k < nJ - 1; k++) pushBone(chain[k], chain[k + 1], 1.0);
      }
      for (let k = bc; k < 24; k++) {
        bones[k * 4] = 0;
        bones[k * 4 + 1] = 0;
        bones[k * 4 + 2] = 0;
        bones[k * 4 + 3] = 0;
        boneW[k] = 0;
      }
      st.boneCount = bc;

      // fingertip flares
      const tips = st.tipGlow;
      const tipDefaults = [0.26, 0.30, 0.30, 0.24, 0.22];
      for (let k = 0; k < 5; k++) tips[k] = tipDefaults[k];
      switch (hand.gesture) {
        case 'POINT':
          tips[1] = 1.3;
          break;
        case 'VICTORY':
          tips[1] = 0.95;
          tips[2] = 0.95;
          break;
        case 'PINCH':
          // the two tips nearly touch, so their flares overlap: keep each moderate
          // to get a hot spark with a gradient instead of a clipped white ball
          tips[0] = 0.8;
          tips[1] = 0.8;
          break;
        case 'THUMB_UP':
          tips[0] = 1.3;
          break;
        case 'FIST':
          for (let k = 0; k < 5; k++) tips[k] = 0.07;
          break;
        default:
          break;
      }
      const tipMul = (1 + pulse * 1.3) * (0.72 + 0.42 * hand.openness) * reveal;
      for (let k = 0; k < 5; k++) {
        const q = rx(P[TIP_INDICES[k]]);
        st.tipPos[k * 2] = q.x;
        st.tipPos[k * 2 + 1] = q.y;
        st.tipGlow[k] = tips[k] * tipMul;
      }

      // pinch lightning arcs
      const arcSeg = st.arcSeg;
      const arcW = st.arcW;
      arcSeg.fill(0);
      arcW.fill(0);
      let arcsActive = false;
      // only arc across a real gap between the tips; when they touch, flares + swirl carry the effect
      const pinchGap = Math.hypot(P[4].x - P[8].x, P[4].y - P[8].y);
      const arcGate = smoothstep(geom.scale * 0.17, geom.scale * 0.36, pinchGap);
      const pinchI = clamp((hand.pinchStrength - 0.26) / 0.42, 0, 1) * arcGate;
      if (pinchI > 0.02 && reveal > 0.5) {
        arcsActive = true;
        const a = rx(P[4]);
        const b = rx(P[8]);
        const tick = Math.floor(now / 55);
        const salt = hand.id * 7 + 1;
        const main = this.buildArc(a, b, 5, geom.scale * 0.085, 0.02, tick, salt);
        const sec = this.buildArc(a, b, 3, geom.scale * 0.17, 0.015, tick, salt + 3.3);
        const flick = 0.8 + 0.25 * Math.sin(now * 0.031 + hand.id);
        let slot = 0;
        const writeArc = (pts: Pt[], weights: number[], ws: number): void => {
          for (let k = 0; k + 1 < pts.length && slot < 8; k++) {
            const p0 = pts[k];
            const p1 = pts[k + 1];
            arcSeg[slot * 4] = p0.x;
            arcSeg[slot * 4 + 1] = p0.y;
            arcSeg[slot * 4 + 2] = p1.x;
            arcSeg[slot * 4 + 3] = p1.y;
            arcW[slot] = weights[k] * ws;
            slot++;
          }
        };
        writeArc(main.pts, main.weights, pinchI * flick * reveal);
        writeArc(sec.pts, sec.weights, 0.42 * pinchI * flick * reveal);
      }

      // pointing beam
      const beamTarget = hand.gesture === 'POINT' ? 1 : 0;
      st.beamI += (beamTarget - st.beamI) * (1 - Math.exp(-dtSec * (beamTarget > st.beamI ? 18 : 7)));
      const beamI = st.beamI * reveal;
      let beamA: [number, number] = [0, 0];
      let beamB: [number, number] = [0, 0];
      if (st.beamI > 0.01) {
        const tip = rx(P[8]);
        const mcp = rx(P[5]);
        let dx = tip.x - mcp.x;
        let dy = tip.y - mcp.y;
        const dl = Math.hypot(dx, dy) || 1;
        dx /= dl;
        dy /= dl;
        const sx = tip.x + dx * geom.scale * 0.015;
        const sy = tip.y + dy * geom.scale * 0.015;
        beamA = [sx, sy];
        beamB = [sx + dx * geom.scale * 1.35, sy + dy * geom.scale * 1.35];
      }

      // shockwave ring
      let ring: [number, number, number, number] = [0, 0, 0, 0];
      const ringAge = (now - st.gestureChangedAt) / 1000;
      if (st.gestureChangedAt > 0 && ringAge >= 0 && ringAge < 0.72) {
        const u = ringAge / 0.72;
        ring = [
          geom.atmoPalmX,
          geom.atmoPalmY,
          geom.scale * (0.14 + u * 1.05),
          Math.pow(1 - u, 1.7) * 1.2 * reveal,
        ];
      }

      prepared.push({
        hand,
        st,
        outline,
        geom,
        particles: pctx,
        accent,
        reveal,
        pulse,
        glitch,
        ring,
        beamA,
        beamB,
        beamI,
        arcsActive,
      });
    }

    if (prepared.length === 0) {
      this.clear();
      return;
    }

    // -----------------------------------------------------------------------
    // 1. Scene pass (HDR, additive)
    // -----------------------------------------------------------------------
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtScene.fbo);
    gl.viewport(0, 0, this.rw, this.rh);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.bindVertexArray(this.fsVao);

    const time = this.time;
    let instCount = 0;
    let maxGlitch = 0;

    for (const pr of prepared) {
      const { st, geom, outline, accent, reveal, pulse, glitch } = pr;
      if (glitch > maxGlitch) maxGlitch = glitch;
      if (!this.prepareSdf(outline.points, geom)) continue;

      // ---- L0: atmosphere + dust ----
      let p = this.progAtmo;
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.sdfTex);
      gl.uniform2f(p.loc('uRes'), this.rw, this.rh);
      gl.uniform2f(p.loc('uDev'), this.devX, this.devY);
      gl.uniform2f(p.loc('uAtmoPos'), geom.ax0, geom.ay0);
      gl.uniform2f(p.loc('uAtmoSize'), geom.abw, geom.abh);
      gl.uniform2f(p.loc('uPalmRel'), geom.atmoPalmX, geom.atmoPalmY);
      gl.uniform1f(p.loc('uScalePx'), geom.scale);
      gl.uniform1f(p.loc('uTime'), time);
      gl.uniform3f(p.loc('uAccent'), accent[0], accent[1], accent[2]);
      gl.uniform1f(p.loc('uSeed'), st.seed);
      gl.uniform1f(p.loc('uReveal'), Math.min(1, reveal * 1.5));
      gl.uniform2f(p.loc('uParallax'), clamp(st.velX * 0.08, -70, 70), clamp(st.velY * 0.08, -70, 70));
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // ---- L1: backshell ghost ----
      p = this.progBack;
      gl.useProgram(p.prog);
      gl.uniform1i(p.loc('uSd'), 0);
      gl.uniform2f(p.loc('uRes'), this.rw, this.rh);
      gl.uniform2f(p.loc('uDev'), this.devX, this.devY);
      gl.uniform2f(p.loc('uRectPos'), geom.x0, geom.y0);
      gl.uniform2f(p.loc('uRectSize'), geom.bw, geom.bh);
      gl.uniform1f(p.loc('uScalePx'), geom.scale);
      gl.uniform1f(p.loc('uMaskScale'), MASK_SCALE);
      gl.uniform1f(p.loc('uTime'), time);
      gl.uniform3f(p.loc('uAccent'), accent[0], accent[1], accent[2]);
      gl.uniform1f(p.loc('uSeed'), st.seed);
      gl.uniform1f(p.loc('uReveal'), reveal);
      gl.uniform1f(p.loc('uGlitch'), glitch);
      gl.uniform2f(p.loc('uVel'), clamp(st.velX / Math.max(geom.scale, 1), -4, 4), clamp(st.velY / Math.max(geom.scale, 1), -4, 4));
      gl.uniform2f(p.loc('uPalm'), geom.palmRelX / geom.bw, geom.palmRelY / geom.bh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // ---- L3: body ----
      p = this.progBody;
      gl.useProgram(p.prog);
      gl.uniform1i(p.loc('uSd'), 0);
      gl.uniform2f(p.loc('uRes'), this.rw, this.rh);
      gl.uniform2f(p.loc('uDev'), this.devX, this.devY);
      gl.uniform2f(p.loc('uRectPos'), geom.x0, geom.y0);
      gl.uniform2f(p.loc('uRectSize'), geom.bw, geom.bh);
      gl.uniform2f(p.loc('uTexSize'), geom.gw, geom.gh);
      gl.uniform1f(p.loc('uScalePx'), geom.scale);
      gl.uniform1f(p.loc('uMaskScale'), MASK_SCALE);
      gl.uniform1f(p.loc('uTime'), time);
      gl.uniform3f(p.loc('uAccent'), accent[0], accent[1], accent[2]);
      gl.uniform1f(p.loc('uSeed'), st.seed);
      gl.uniform1f(p.loc('uReveal'), reveal);
      gl.uniform1f(p.loc('uPulse'), pulse);
      gl.uniform1f(p.loc('uGlitch'), glitch);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // ---- L2/L5: energy ----
      p = this.progEnergy;
      gl.useProgram(p.prog);
      gl.uniform1i(p.loc('uSd'), 0);
      gl.uniform2f(p.loc('uRes'), this.rw, this.rh);
      gl.uniform2f(p.loc('uDev'), this.devX, this.devY);
      gl.uniform2f(p.loc('uRectPos'), geom.ax0, geom.ay0);
      gl.uniform2f(p.loc('uRectSize'), geom.abw, geom.abh);
      gl.uniform2f(p.loc('uSdPos'), geom.x0, geom.y0);
      gl.uniform2f(p.loc('uSdSize'), geom.bw, geom.bh);
      gl.uniform1f(p.loc('uScalePx'), geom.scale);
      gl.uniform1f(p.loc('uMaskScale'), MASK_SCALE);
      gl.uniform1f(p.loc('uTime'), time);
      gl.uniform3f(p.loc('uAccent'), accent[0], accent[1], accent[2]);
      gl.uniform1f(p.loc('uSeed'), st.seed);
      gl.uniform1f(p.loc('uReveal'), reveal);
      gl.uniform1f(p.loc('uPulse'), pulse);
      gl.uniform4fv(p.loc('uBones[0]'), st.bones);
      gl.uniform1fv(p.loc('uBoneW[0]'), st.boneW);
      gl.uniform1i(p.loc('uBoneCount'), st.boneCount);
      gl.uniform2fv(p.loc('uTips[0]'), st.tipPos);
      gl.uniform1fv(p.loc('uTipGlow[0]'), st.tipGlow);
      gl.uniform4fv(p.loc('uArcSeg[0]'), st.arcSeg);
      gl.uniform1fv(p.loc('uArcW[0]'), st.arcW);
      gl.uniform2f(p.loc('uBeamA'), pr.beamA[0], pr.beamA[1]);
      gl.uniform2f(p.loc('uBeamB'), pr.beamB[0], pr.beamB[1]);
      gl.uniform1f(p.loc('uBeamI'), pr.beamI);
      gl.uniform3f(p.loc('uRing'), pr.ring[0], pr.ring[1], pr.ring[2]);
      gl.uniform1f(p.loc('uRingI'), pr.ring[3]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // collect particle instances
      if (instCount < MAX_INSTANCES) {
        instCount += st.particles.writeInstances(
          this.instData,
          instCount * 8,
          MAX_INSTANCES - instCount,
          pr.particles
        );
      }
    }

    // ---- L4: particles ----
    if (instCount > 0) this.drawParticles(instCount);

    // -----------------------------------------------------------------------
    // 2. Post chain
    // -----------------------------------------------------------------------
    this.postProcess(maxGlitch);
  }

  // -------------------------------------------------------------------------
  // Post-processing
  // -------------------------------------------------------------------------

  private postProcess(maxGlitch: number): void {
    const gl = this.gl;
    const time = this.time;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.fsVao);

    const down = (dst: RT, src: RT, threshold: number): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      const p = this.progDown;
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, src.tex);
      gl.uniform1i(p.loc('uTex'), 0);
      gl.uniform2f(p.loc('uStep'), 0.5 / dst.w, 0.5 / dst.h);
      gl.uniform1f(p.loc('uThreshold'), threshold);
      gl.uniform1f(p.loc('uKnee'), POST.knee);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    down(this.rtHalf!, this.rtScene!, POST.threshold);
    down(this.rtQuarter!, this.rtHalf!, -1);
    down(this.rtEighth!, this.rtQuarter!, -1);
    down(this.rtSixteenth!, this.rtEighth!, -1);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    const up = (dst: RT, src: RT): void => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      const p = this.progUp;
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, src.tex);
      gl.uniform1i(p.loc('uTex'), 0);
      gl.uniform2f(p.loc('uTexel'), 1 / src.w, 1 / src.h);
      gl.uniform1f(p.loc('uRadius'), 1.0);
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
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, src.tex);
      gl.uniform1i(p.loc('uTex'), 0);
      gl.uniform2f(p.loc('uTexel'), 1 / src.w, 1 / src.h);
      gl.uniform1f(p.loc('uSpread'), spread);
      gl.uniform1f(p.loc('uAtten'), atten);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    streak(this.rtStreakA!, this.rtQuarter!, 5.0, 0.8);
    streak(this.rtStreakB!, this.rtStreakA!, 10.0, 0.84);

    // composite to the default framebuffer
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.rw, this.rh);
    const pc = this.progComposite;
    gl.useProgram(pc.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rtScene!.tex);
    gl.uniform1i(pc.loc('uScene'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.rtHalf!.tex);
    gl.uniform1i(pc.loc('uBloom'), 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.rtStreakB!.tex);
    gl.uniform1i(pc.loc('uStreak'), 2);
    gl.uniform2f(pc.loc('uRes'), this.rw, this.rh);
    gl.uniform1f(pc.loc('uTime'), time);
    gl.uniform1f(pc.loc('uCA'), POST.ca);
    gl.uniform1f(pc.loc('uBloomI'), POST.bloom);
    gl.uniform1f(pc.loc('uStreakI'), POST.streak);
    gl.uniform1f(pc.loc('uVignette'), POST.vignette);
    gl.uniform1f(pc.loc('uGrain'), POST.grain);
    gl.uniform1f(pc.loc('uExposure'), POST.exposure);
    gl.uniform1f(pc.loc('uGlitch'), maxGlitch);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
  }

  private drawParticles(count: number): void {
    const gl = this.gl;
    const p = this.progParticle;
    gl.useProgram(p.prog);
    gl.bindVertexArray(this.partVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.partBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instData, 0, count * 8);
    gl.uniform2f(p.loc('uRes'), this.rw, this.rh);
    gl.uniform2f(p.loc('uDev'), this.devX, this.devY);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
    gl.bindVertexArray(this.fsVao);
  }

  // -------------------------------------------------------------------------
  // Geometry / SDF
  // -------------------------------------------------------------------------

  private computeGeometry(outline: HandOutlineResult, hand: TrackedHand, W: number, H: number): Geom | null {
    const { points, scale } = outline;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const p of points) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (!isFinite(minX) || !isFinite(minY)) return null;
    const margin = Math.max(18, scale * 0.075);
    const x0 = Math.floor(minX - margin);
    const y0 = Math.floor(minY - margin);
    const bw = Math.max(4, Math.ceil(maxX + margin) - x0);
    const bh = Math.max(4, Math.ceil(maxY + margin) - y0);
    const gw = Math.max(8, Math.min(1400, Math.round(bw * MASK_SCALE)));
    const gh = Math.max(8, Math.min(1400, Math.round(bh * MASK_SCALE)));

    const atmoMargin = Math.max(70, scale * 0.62);
    const ax0 = Math.floor(minX - atmoMargin);
    const ay0 = Math.floor(minY - atmoMargin);
    const abw = Math.ceil(maxX + atmoMargin) - ax0;
    const abh = Math.ceil(maxY + atmoMargin) - ay0;

    const palmX = hand.palmCenter.x * W;
    const palmY = hand.palmCenter.y * H;
    return {
      x0,
      y0,
      bw,
      bh,
      gw,
      gh,
      ax0,
      ay0,
      abw,
      abh,
      palmRelX: palmX - x0,
      palmRelY: palmY - y0,
      atmoPalmX: palmX - ax0,
      atmoPalmY: palmY - ay0,
      scale,
    };
  }

  /** Rasterises the silhouette, runs the EDT and uploads the SDF to texture unit 0. */
  private prepareSdf(points: Pt[], geom: Geom): boolean {
    const gl = this.gl;
    const { x0, y0, bw, bh, gw, gh } = geom;
    const canvas = this.maskCanvas;
    if (canvas.width !== gw) canvas.width = gw;
    if (canvas.height !== gh) canvas.height = gh;
    const ctx = this.maskCtx;
    const sx = gw / bw;
    const sy = gh / bh;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, gw, gh);
    ctx.setTransform(sx, 0, 0, sy, -x0 * sx, -y0 * sy);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
    ctx.fill();

    const data = ctx.getImageData(0, 0, gw, gh).data;
    const n = gw * gh;
    if (this.maskU8.length < n) {
      this.maskU8 = new Uint8Array(n);
      this.featOut = new Uint8Array(n);
      this.featIn = new Uint8Array(n);
    }
    const mask = this.maskU8;
    const featOut = this.featOut;
    const featIn = this.featIn;
    let inside = 0;
    for (let i = 0; i < n; i++) {
      const on = data[i * 4 + 3] > 127 ? 1 : 0;
      mask[i] = on;
      featOut[i] = on ? 0 : 1;
      featIn[i] = on;
      inside += on;
    }
    if (inside === 0) return false;

    const distToOutside = distanceTransform(featOut, gw, gh);
    const distToInside = distanceTransform(featIn, gw, gh);
    if (this.sdF32.length < n * 2) this.sdF32 = new Float32Array(n * 2);
    const sdData = this.sdF32;
    for (let i = 0; i < n; i++) {
      sdData[i * 2] = mask[i] ? distToOutside[i] - 0.5 : -(distToInside[i] - 0.5);
      sdData[i * 2 + 1] = 0;
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sdfTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, gw, gh, 0, gl.RG, gl.FLOAT, this.sdF32);
    return true;
  }

  // -------------------------------------------------------------------------
  // State helpers
  // -------------------------------------------------------------------------

  private getState(hand: TrackedHand, now: number): HandState {
    let st = this.states.get(hand.id);
    if (!st) {
      const target = hexToLinear(GESTURE_META[hand.gesture].color);
      st = {
        firstSeen: now,
        lastSeen: now,
        gesture: hand.gesture,
        gestureChangedAt: -1e9,
        pulse: 0,
        beamI: 0,
        prevX: 0,
        prevY: 0,
        hasPrev: false,
        velX: 0,
        velY: 0,
        accent: [target[0], target[1], target[2]],
        seed: 0.137 + hand.id * 0.31,
        glitchNext: now + 3800 + hand.id * 1700,
        glitchStart: 0,
        glitchDur: 120,
        glitchOn: false,
        glitchValue: 0,
        particles: new HandParticles(1337 + hand.id * 977),
        bones: new Float32Array(24 * 4),
        boneW: new Float32Array(24),
        boneCount: 0,
        tipPos: new Float32Array(5 * 2),
        tipGlow: new Float32Array(5),
        arcSeg: new Float32Array(8 * 4),
        arcW: new Float32Array(8),
      };
      this.states.set(hand.id, st);
    }
    return st;
  }

  /** Jagged lightning polyline between `a` and `b`, jittered deterministically per tick. */
  private buildArc(
    a: Pt,
    b: Pt,
    segs: number,
    jitter: number,
    inset: number,
    tick: number,
    salt: number
  ): { pts: Pt[]; weights: number[] } {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const pts: Pt[] = [];
    const weights: number[] = [];
    for (let k = 0; k <= segs; k++) {
      const t = inset + (1 - inset * 2) * (k / segs);
      let off = 0;
      if (k > 0 && k < segs) {
        const r = hashN(tick * 17.31 + k * 5.7 + salt * 3.3) * 2 - 1;
        off = r * jitter * Math.sin(Math.PI * (k / segs));
      }
      pts.push({ x: a.x + dx * t + nx * off, y: a.y + dy * t + ny * off });
      if (k < segs) weights.push(0.75 + hashN(tick * 7.7 + k * 3.1 + salt) * 0.45);
    }
    return { pts, weights };
  }

  // -------------------------------------------------------------------------
  // Render target helpers
  // -------------------------------------------------------------------------

  private createRT(w: number, h: number): RT {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error('Failed to create render target texture');
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, this.rtFormat, w, h, 0, gl.RGBA, this.rtType, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    if (!fbo) throw new Error('Failed to create framebuffer');
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, w, h };
  }

  private disposeTargets(): void {
    const gl = this.gl;
    const list = [
      this.rtScene,
      this.rtHalf,
      this.rtQuarter,
      this.rtEighth,
      this.rtSixteenth,
      this.rtStreakA,
      this.rtStreakB,
    ];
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
}

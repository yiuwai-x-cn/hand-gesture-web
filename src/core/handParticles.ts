import type { GestureType } from '../types/hand';

/**
 * CPU-simulated particle pool for one hand, rendered as GPU instances (stretched streaks).
 *
 * Particle kinds:
 *   0 ember  - peels off the silhouette edge and curls upward (dissolve boundary embers)
 *   1 inner  - slow drifting motes inside the hand volume
 *   2 jet    - fast burst from a fingertip (POINT / VICTORY / THUMB_UP)
 *   3 burst  - radial ring emitted on gesture switch / shockwave
 *   4 swirl  - pulled into a vortex (FIST -> palm, PINCH -> pinch midpoint)
 */

export interface Pt {
  x: number;
  y: number;
}

export interface ParticleCtx {
  now: number;
  dt: number;
  accent: [number, number, number];
  scale: number;
  outline: Pt[];
  palm: Pt;
  pinchMid: Pt;
  gesture: GestureType;
  thumbTip: Pt;
  indexTip: Pt;
  indexDir: Pt;
  middleTip: Pt;
  middleDir: Pt;
  thumbDir: Pt;
  handVel: Pt;
  reveal: number;
}

const MAX = 1500;
const TAU = Math.PI * 2;

const M_EMBER = 0;
const M_INNER = 1;
const M_JET = 2;
const M_BURST = 3;
const M_SWIRL = 4;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class HandParticles {
  private n = 0;
  private x = new Float32Array(MAX);
  private y = new Float32Array(MAX);
  private vx = new Float32Array(MAX);
  private vy = new Float32Array(MAX);
  private age = new Float32Array(MAX);
  private life = new Float32Array(MAX);
  private size = new Float32Array(MAX);
  private tint = new Float32Array(MAX);
  private seed = new Float32Array(MAX);
  private mode = new Uint8Array(MAX);

  private accEdge = 0;
  private accInner = 0;
  private accJet = 0;
  private accSwirl = 0;
  private accTrail = 0;
  private jetFlip = false;

  private rng: () => number;

  constructor(seed: number) {
    this.rng = mulberry32(seed);
  }

  public get count(): number {
    return this.n;
  }

  private add(
    mode: number,
    x: number,
    y: number,
    vx: number,
    vy: number,
    life: number,
    size: number,
    tint: number
  ): void {
    if (this.n >= MAX) return;
    const i = this.n++;
    this.mode[i] = mode;
    this.x[i] = x;
    this.y[i] = y;
    this.vx[i] = vx;
    this.vy[i] = vy;
    this.age[i] = 0;
    this.life[i] = life;
    this.size[i] = size;
    this.tint[i] = tint;
    this.seed[i] = this.rng();
  }

  private kill(i: number): void {
    const last = --this.n;
    if (i !== last) {
      this.mode[i] = this.mode[last];
      this.x[i] = this.x[last];
      this.y[i] = this.y[last];
      this.vx[i] = this.vx[last];
      this.vy[i] = this.vy[last];
      this.age[i] = this.age[last];
      this.life[i] = this.life[last];
      this.size[i] = this.size[last];
      this.tint[i] = this.tint[last];
      this.seed[i] = this.seed[last];
    }
  }

  private randomOutlinePoint(ctx: ParticleCtx): Pt {
    const pts = ctx.outline;
    const idx = Math.min(pts.length - 1, Math.floor(this.rng() * pts.length));
    return pts[idx];
  }

  private spawnEdge(ctx: ParticleCtx, vScale: number, sizeK: number): void {
    const p = this.randomOutlinePoint(ctx);
    let nx = p.x - ctx.palm.x;
    let ny = p.y - ctx.palm.y;
    const nl = Math.hypot(nx, ny) || 1;
    nx /= nl;
    ny /= nl;
    const sp = (14 + this.rng() * 46) * vScale;
    this.add(
      M_EMBER,
      p.x + (this.rng() - 0.5) * 4,
      p.y + (this.rng() - 0.5) * 4,
      nx * sp + ctx.handVel.x * 0.06 + (this.rng() - 0.5) * 18,
      ny * sp + ctx.handVel.y * 0.06 - (18 + this.rng() * 26),
      0.7 + this.rng() * 1.25,
      (1.0 + this.rng() * 1.5) * sizeK,
      0.05 + this.rng() * 0.5
    );
  }

  private spawnInner(ctx: ParticleCtx, sizeK: number): void {
    const e = this.randomOutlinePoint(ctx);
    const t = Math.sqrt(this.rng());
    const x = ctx.palm.x + (e.x - ctx.palm.x) * t;
    const y = ctx.palm.y + (e.y - ctx.palm.y) * t;
    this.add(
      M_INNER,
      x,
      y,
      (this.rng() - 0.5) * 28 + ctx.handVel.x * 0.15,
      (this.rng() - 0.5) * 28 - 8 + ctx.handVel.y * 0.15,
      1.0 + this.rng() * 1.4,
      (0.7 + this.rng() * 1.0) * sizeK,
      0.15 + this.rng() * 0.55
    );
  }

  private spawnJet(ctx: ParticleCtx, tip: Pt, dir: Pt, vScale: number, sizeK: number): void {
    const jitter = (this.rng() - 0.5) * 0.20;
    const cs = Math.cos(jitter);
    const sn = Math.sin(jitter);
    const dx = dir.x * cs - dir.y * sn;
    const dy = dir.x * sn + dir.y * cs;
    const sp = (150 + this.rng() * 260) * vScale;
    this.add(
      M_JET,
      tip.x + dir.x * ctx.scale * 0.02 + (this.rng() - 0.5) * 3,
      tip.y + dir.y * ctx.scale * 0.02 + (this.rng() - 0.5) * 3,
      dx * sp,
      dy * sp,
      0.34 + this.rng() * 0.5,
      (1.1 + this.rng() * 1.3) * sizeK,
      0.55 + this.rng() * 0.45
    );
  }

  private spawnSwirl(ctx: ParticleCtx, sizeK: number): void {
    const e = this.randomOutlinePoint(ctx);
    const t = 0.2 + this.rng() * 0.85;
    const x = ctx.palm.x + (e.x - ctx.palm.x) * t;
    const y = ctx.palm.y + (e.y - ctx.palm.y) * t;
    const target = ctx.gesture === 'PINCH' ? ctx.pinchMid : ctx.palm;
    const dx = target.x - x;
    const dy = target.y - y;
    const d = Math.hypot(dx, dy) || 1;
    const sp = (50 + this.rng() * 90) * (ctx.scale / 300);
    this.add(
      M_SWIRL,
      x,
      y,
      (dx / d) * sp * 0.6 - (dy / d) * sp * 0.5,
      (dy / d) * sp * 0.6 + (dx / d) * sp * 0.5,
      0.55 + this.rng() * 0.9,
      (0.9 + this.rng() * 1.1) * sizeK,
      0.3 + this.rng() * 0.55
    );
  }

  private spawnTrail(ctx: ParticleCtx, vx: number, vy: number, sizeK: number): void {
    const p = this.randomOutlinePoint(ctx);
    this.add(
      M_EMBER,
      p.x + (this.rng() - 0.5) * 5,
      p.y + (this.rng() - 0.5) * 5,
      vx + (this.rng() - 0.5) * 16,
      vy + (this.rng() - 0.5) * 16,
      0.3 + this.rng() * 0.45,
      (1.0 + this.rng() * 1.3) * sizeK,
      0.25 + this.rng() * 0.5
    );
  }

  /** Radial burst + swirl ring emitted when the gesture changes (shockwave). */
  public burst(palm: Pt, scale: number): void {
    const vScale = Math.max(0.55, Math.min(1.9, scale / 300));
    const count = 130;
    for (let k = 0; k < count; k++) {
      const ang = (k / count) * TAU + this.rng() * 0.12;
      const dx = Math.cos(ang);
      const dy = Math.sin(ang);
      const r0 = scale * (0.06 + this.rng() * 0.16);
      const sp = (120 + Math.pow(this.rng(), 1.6) * 430) * vScale;
      this.add(
        M_BURST,
        palm.x + dx * r0,
        palm.y + dy * r0,
        dx * sp,
        dy * sp,
        0.45 + this.rng() * 0.6,
        (1.1 + this.rng() * 1.5) * Math.max(0.7, Math.min(1.8, scale / 300)),
        0.25 + this.rng() * 0.7
      );
    }
  }

  public update(ctx: ParticleCtx): void {
    const dt = Math.min(0.05, Math.max(0.001, ctx.dt));
    const vScale = Math.max(0.55, Math.min(1.9, ctx.scale / 300));
    const sizeK = Math.max(0.7, Math.min(1.8, ctx.scale / 300));
    const g = ctx.gesture;
    const t = ctx.now / 1000;

    // ---- spawning ----
    const edgeRate = (g === 'OPEN_PALM' ? 62 : 42) * (ctx.reveal >= 1 ? 1 : 0.55);
    this.accEdge += edgeRate * dt;
    while (this.accEdge >= 1) {
      this.accEdge -= 1;
      this.spawnEdge(ctx, vScale, sizeK);
    }

    const innerRate = g === 'FIST' ? 48 : g === 'PINCH' ? 36 : 22;
    this.accInner += innerRate * dt;
    while (this.accInner >= 1) {
      this.accInner -= 1;
      this.spawnInner(ctx, sizeK);
    }

    let jetRate = 0;
    if (g === 'POINT') jetRate = 125;
    else if (g === 'VICTORY') jetRate = 85;
    else if (g === 'THUMB_UP') jetRate = 100;
    this.accJet += jetRate * dt;
    while (this.accJet >= 1) {
      this.accJet -= 1;
      if (g === 'POINT') {
        this.spawnJet(ctx, ctx.indexTip, ctx.indexDir, vScale, sizeK);
      } else if (g === 'VICTORY') {
        this.jetFlip = !this.jetFlip;
        if (this.jetFlip) this.spawnJet(ctx, ctx.indexTip, ctx.indexDir, vScale, sizeK);
        else this.spawnJet(ctx, ctx.middleTip, ctx.middleDir, vScale, sizeK);
      } else if (g === 'THUMB_UP') {
        this.spawnJet(ctx, ctx.thumbTip, ctx.thumbDir, vScale, sizeK);
      }
    }

    const swirlRate = g === 'FIST' ? 85 : g === 'PINCH' ? 72 : 0;
    this.accSwirl += swirlRate * dt;
    while (this.accSwirl >= 1) {
      this.accSwirl -= 1;
      this.spawnSwirl(ctx, sizeK);
    }

    const speed = Math.hypot(ctx.handVel.x, ctx.handVel.y);
    if (speed > 170) {
      const trailRate = Math.min(95, (speed - 170) * 0.07);
      this.accTrail += trailRate * dt;
      while (this.accTrail >= 1) {
        this.accTrail -= 1;
        this.spawnTrail(ctx, -ctx.handVel.x * 0.12, -ctx.handVel.y * 0.12, sizeK);
      }
    } else {
      this.accTrail = 0;
    }

    // ---- integrate ----
    const target = g === 'PINCH' ? ctx.pinchMid : ctx.palm;
    const pullBase = (g === 'PINCH' ? 520 : 380) * vScale;
    const swirlBase = 300 * vScale;
    let i = 0;
    while (i < this.n) {
      this.age[i] += dt;
      const lifeF = this.age[i] / this.life[i];
      if (lifeF >= 1) {
        this.kill(i);
        continue;
      }
      const sd = this.seed[i];
      const m = this.mode[i];
      let ax = 0;
      let ay = 0;
      let drag = 1.5;
      if (m === M_EMBER) {
        ax = Math.sin(this.y[i] * 0.018 + t * 1.1 + sd * TAU) * 26;
        ay = -16 - 14 * sd + Math.cos(this.x[i] * 0.015 - t * 0.9 + sd * 9.0) * 18;
      } else if (m === M_INNER) {
        ax = Math.sin(this.y[i] * 0.02 - t * 1.4 + sd * TAU) * 20;
        ay = Math.cos(this.x[i] * 0.017 + t * 1.2 + sd * 7.0) * 20 - 8;
        drag = 1.9;
      } else if (m === M_JET) {
        ax = Math.sin(this.y[i] * 0.02 + t * 2.0 + sd * TAU) * 40;
        ay = Math.cos(this.x[i] * 0.02 - t * 1.7 + sd * 5.0) * 40;
        drag = 2.6;
      } else if (m === M_BURST) {
        ax = Math.sin(this.y[i] * 0.02 + t * 1.6 + sd * TAU) * 30;
        ay = Math.cos(this.x[i] * 0.02 - t * 1.3 + sd * 8.0) * 30;
        drag = 2.3;
      } else {
        const dx = target.x - this.x[i];
        const dy = target.y - this.y[i];
        const d = Math.hypot(dx, dy) + 1e-3;
        if (d < ctx.scale * 0.032 || lifeF > 0.96) {
          this.kill(i);
          continue;
        }
        const ux = dx / d;
        const uy = dy / d;
        const sign = sd > 0.5 ? 1 : -1;
        ax = ux * pullBase - uy * swirlBase * sign * 0.6;
        ay = uy * pullBase + ux * swirlBase * sign * 0.6;
        drag = 0.8;
      }
      this.vx[i] += ax * dt;
      this.vy[i] += ay * dt;
      const damp = Math.exp(-drag * dt);
      this.vx[i] *= damp;
      this.vy[i] *= damp;
      this.x[i] += this.vx[i] * dt;
      this.y[i] += this.vy[i] * dt;
      i++;
    }
  }

  /** Writes instanced particle data: stride 8 floats = pos(2), vel(2), size(1), color(3). */
  public writeInstances(out: Float32Array, offset: number, maxCount: number, ctx: ParticleCtx): number {
    let written = 0;
    const [ar, ag, ab] = ctx.accent;
    const t = ctx.now / 1000;
    for (let i = 0; i < this.n && written < maxCount; i++) {
      const lifeF = this.age[i] / this.life[i];
      const fadeIn = Math.min(1, lifeF / 0.1);
      let fadeOut = 1;
      if (lifeF > 0.55) {
        const u = (lifeF - 0.55) / 0.45;
        fadeOut = 1 - u * u * (3 - 2 * u);
      }
      const sd = this.seed[i];
      const flick = 0.68 + 0.32 * Math.sin(t * (9 + 14 * sd) + sd * 41);
      const alpha = fadeIn * fadeOut * flick;
      const m = this.mode[i];
      const boost = m === M_JET ? 2.1 : m === M_BURST ? 1.5 : m === M_EMBER ? 1.5 : 1.2;
      const tint = this.tint[i];
      const size = this.size[i] * (0.55 + 0.45 * (1 - lifeF));
      const k = offset + written * 8;
      out[k] = this.x[i];
      out[k + 1] = this.y[i];
      out[k + 2] = this.vx[i];
      out[k + 3] = this.vy[i];
      out[k + 4] = size;
      const e = alpha * boost;
      out[k + 5] = (ar + (0.86 - ar) * tint) * e;
      out[k + 6] = (ag + (0.97 - ag) * tint) * e;
      out[k + 7] = (ab + (1.0 - ab) * tint) * e;
      written++;
    }
    return written;
  }
}

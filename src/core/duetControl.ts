import { clamp, norm } from './handGeometry';
import type { Vec2, Vec3 } from '../types/hand';

export type DuetState = 'waiting' | 'ready' | 'engaged' | 'released' | 'cancelled';
export interface DuetStep {
  state: DuetState;
  progress: number;
  span: number;
  startedAt: number;
}
export interface DuetOptions {
  /** Close enough to compare while both hands remain distinguishable. */
  minSpan: number;
  maxSpan?: number;
  /** Normalized grip that can be extended after large travel; not a permanent spatial clamp. */
  relative?: boolean;
  allow?: (a: Vec3[], b: Vec3[]) => boolean;
}
export interface DuetView {
  state: DuetState;
  progress: number;
  a: Vec2;
  b: Vec2;
  startA: Vec2;
  startB: Vec2;
}

/**
 * Bilateral holds are staged: approach, align, commit, then release on separation.
 * The first and last gestures always describe the actual hand positions, not a proxy cursor.
 */
export class DuetControl {
  private state: DuetState = 'waiting';
  private readyAt = -1;
  private started = 0;
  private releasedAt = -1;
  private frozen = false;
  private grip = 1;
  private a: Vec2 = { x: 0, y: 0 };
  private b: Vec2 = { x: 0, y: 0 };
  private startA: Vec2 = { x: 0, y: 0 };
  private startB: Vec2 = { x: 0, y: 0 };

  public constructor(private options: DuetOptions) {}
  public get current(): DuetView {
    return { state: this.state, progress: this.grip, a: this.a, b: this.b, startA: this.startA, startB: this.startB };
  }
  public reset(): void {
    this.state = 'waiting';
    this.readyAt = -1;
    this.frozen = false;
  }
  private meets(a: Vec3[], b: Vec3[]): boolean {
    const dx = a[9].x - b[9].x, dy = a[9].y - b[9].y;
    const d = Math.hypot(dx, dy);
    const aligned = Math.abs(dx) > Math.abs(dy) * 0.30 && Math.abs(dx) < 0.72 && Math.abs(dy) < 0.33;
    return d >= this.options.minSpan && d <= (this.options.maxSpan ?? 1.7) && aligned && (!this.options.allow || this.options.allow(a, b));
  }
  /** independent: the palms have another single-hand role, so a set-up candidate must not steal them. */
  public update(a: Vec3[] | null, b: Vec3[] | null, now: number, independent = false): DuetStep | null {
    if (!a || !b) {
      this.readyAt = -1;
      if (this.state === 'engaged' || this.state === 'ready') return this.finish('cancelled', now);
      if (this.state === 'released' && now - this.releasedAt > 320) this.state = 'waiting';
      return null;
    }
    if (this.frozen) {
      if (this.state === 'released' && now - this.releasedAt > 320) { this.state = 'waiting'; this.frozen = false; }
      return null;
    }
    const meets = this.meets(a, b);
    const pa = { x: a[9].x, y: a[9].y }, pb = { x: b[9].x, y: b[9].y };
    if (this.state === 'waiting') {
      if (!meets || independent) { this.readyAt = -1; return null; }
      if (this.readyAt < 0) { this.readyAt = now; this.startA = pa; this.startB = pb; }
      const t = clamp((now - this.readyAt) / 105, 0, 1);
      this.a = { x: this.startA.x + (pa.x - this.startA.x) * t, y: this.startA.y + (pa.y - this.startA.y) * t };
      this.b = { x: this.startB.x + (pb.x - this.startB.x) * t, y: this.startB.y + (pb.y - this.startB.y) * t };
      if (t < 1) return null;
      this.state = 'ready'; this.started = now; this.grip = 1;
      return { state: 'ready', progress: 1, span: norm(this.a, this.b), startedAt: now };
    }
    if (independent) return this.finish(this.state === 'ready' ? 'cancelled' : 'released', now);
    if (!meets) {
      if (this.state === 'engaged') return this.finish('released', now);
      if (now - this.readyAt > 480) return this.finish('cancelled', now);
      return null;
    }
    if (this.state === 'ready') {
      this.a = pa; this.b = pb;
      if (now - this.readyAt >= 245) {
        this.state = 'engaged'; this.started = now; this.grip = 1; this.startA = pa; this.startB = pb;
        return { state: 'engaged', progress: 1, span: norm(pa, pb), startedAt: now };
      }
      return { state: 'ready', progress: 0, span: norm(pa, pb), startedAt: this.started };
    }
    // Reject a spurious single-frame jump to the opposite endpoints without freezing legitimate releases.
    // Tiny independent jitter is absorbed, not fed into the baseline, and moving both hands together doesn't rescale.
    if (Math.hypot((pa.x - this.a.x) - (pb.x - this.b.x), (pa.y - this.a.y) - (pb.y - this.b.y)) > 0.003 || (!this.options.relative && norm(pa, pb) - norm(this.a, this.b) > 0.016)) {
      this.a = pa; this.b = pb;
    }
    this.grip = clamp(norm(this.a, this.b) / Math.max(0.001, norm(this.startA, this.startB)), 0.24, 1.84);
    // Rebase at the normalized travel edge so its value continues without a jump.
    if (this.options.relative && (this.grip > 1.72 || this.grip < 0.40)) {
      const span = Math.max(0.001, norm(this.a, this.b));
      const base = this.options.relative ? 1.2 : span;
      const dx = (this.a.x - this.b.x) / span * base, dy = (this.a.y - this.b.y) / span * base;
      this.startA = { x: this.a.x - dx / 2, y: this.a.y - dy / 2 };
      this.startB = { x: this.a.x + dx / 2, y: this.a.y + dy / 2 };
      this.grip = 1;
    }
    return { state: 'engaged', progress: this.grip, span: norm(this.a, this.b), startedAt: this.started };
  }
  private finish(state: DuetState, now: number): DuetStep {
    if (state === 'cancelled') this.state = 'waiting';
    else { this.state = state; this.frozen = true; this.releasedAt = now; }
    return { state, progress: this.grip, span: norm(this.a, this.b), startedAt: this.started };
  }
}

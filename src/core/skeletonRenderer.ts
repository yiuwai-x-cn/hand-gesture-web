import { renderPalm, type PalmAnchor } from './palmField';
import type { ExperimentModule, HandFrame, TrackedHand } from '../types/hand';
import { palmOutline } from './handGeometry';

const BONES: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12],
  [13, 14], [14, 15], [15, 16], [17, 18], [18, 19], [19, 20],
];

/** Optional diagnostics. The lightweight particle palm is the main display, not the skeleton. */
export class SkeletonRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private width = 1;
  private height = 1;
  public enabled = true;
  public showIndices = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to initialize hand view.');
    this.ctx = ctx;
  }

  public resize(width: number, height: number): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.canvas.width = this.width;
    this.canvas.height = this.height;
  }

  public render(frame: HandFrame, active: ExperimentModule | null, reduced = false): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);
    if (!this.enabled || !active || frame.hands.length === 0) return;
    const now = frame.timestamp;
    for (const hand of frame.hands) {
      const look = active.inspectHand?.(hand.trackingId) ?? { color: '#00f0ff', state: 'idle' as const, action: '', context: undefined };
      const palm = active.inspectPalm?.(hand.trackingId) as PalmAnchor | undefined;
      renderPalm(ctx, palm ?? this.mapHand(hand, look.color, look.state), now, reduced, true);
      if (palm) {
        this.drawConnections(ctx, hand.landmarks, look.color, look.state === 'engaged' ? 1 : 0.60);
      }
      if (this.showIndices) {
        ctx.font = '500 9px ui-monospace, monospace';
        ctx.fillStyle = '#e2f5ff';
        hand.landmarks.forEach((p, i) => ctx.fillText(String(i), p.x * this.width + 9, p.y * this.height - 4));
      }
    }
  }

  private mapHand(hand: TrackedHand, color: string, state: PalmAnchor['state']): PalmAnchor {
    const x = hand.palmCenter.x * this.width;
    const y = hand.palmCenter.y * this.height;
    return {
      x, y, color, state, gesture: hand.gesture, flexibility: Math.max(0.20, 1 - (hand.fingerCurls[1] + hand.fingerCurls[2] + hand.fingerCurls[3] + hand.fingerCurls[4]) / 4),
      radius: Math.max(22, Math.min(95, Math.hypot(hand.landmarks[5].x - hand.landmarks[17].x, hand.landmarks[5].y - hand.landmarks[17].y) * this.width * 0.25)),
    };
  }

  private drawConnections(ctx: CanvasRenderingContext2D, lm: TrackedHand['landmarks'], color: string, opacity: number): void {
    const w = this.width, h = this.height;
    ctx.save();
    const outline = palmOutline(lm);
    ctx.beginPath();
    outline.forEach((p, i) => i === 0 ? ctx.moveTo(p.x * w, p.y * h) : ctx.lineTo(p.x * w, p.y * h));
    ctx.closePath();
    ctx.fillStyle = `${color}12`;
    ctx.fill();
    ctx.globalAlpha = opacity;
    ctx.strokeStyle = `${color}5c`;
    ctx.lineWidth = 1.35;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const [a, b] of BONES) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * w, lm[a].y * h);
      ctx.lineTo(lm[b].x * w, lm[b].y * h);
      ctx.stroke();
    }
    ctx.fillStyle = color;
    for (let i = 0; i < lm.length; i++) {
      if (i % 4 === 0 && i !== 0) continue;
      const radius = i === 8 || i === 12 || i === 16 || i === 20 ? 2.1 : 1.45;
      ctx.beginPath();
      ctx.arc(lm[i].x * w, lm[i].y * h, radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}

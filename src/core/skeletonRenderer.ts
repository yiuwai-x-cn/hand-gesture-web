import { GESTURE_META, type HandFrame, type TrackedHand } from '../types/hand';
import { HandPointRenderer } from './handGL';
import { drawHandOutline } from './handOutline';

/**
 * Hand overlay:
 * - Outline-first mode: a clean 2D silhouette stroke of the hand computed from the 21 landmarks
 *   (particle point-cloud is parked behind `useOutline` for now)
 * - Lightweight 2D HUD layer (reticle, pinch bridge, telemetry badge, indices).
 */
export class SkeletonRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private width = 1;
  private height = 1;
  private dpr = 1;
  private glCanvas: HTMLCanvasElement;
  private handGL: HandPointRenderer;
  public enabled = true;
  public showIndices = false;
  /** Outline-first mode: draw the hand silhouette stroke instead of the GPU particle cloud. */
  public useOutline = true;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Failed to initialize 2D context for skeleton overlay.');
    }
    this.ctx = ctx;

    // Dedicated WebGL canvas layered below the 2D HUD canvas
    const glCanvas = document.createElement('canvas');
    glCanvas.className = 'hand-canvas';
    glCanvas.setAttribute('aria-hidden', 'true');
    if (canvas.parentElement) {
      canvas.parentElement.insertBefore(glCanvas, canvas);
    } else {
      document.body.appendChild(glCanvas);
    }
    this.glCanvas = glCanvas;
    this.handGL = new HandPointRenderer(glCanvas);
  }

  public resize(width: number, height: number): void {
    // 2D HUD stays at 1x CSS resolution to avoid HiDPI fill overhead
    this.dpr = 1;
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.glCanvas.style.width = `${this.width}px`;
    this.glCanvas.style.height = `${this.height}px`;
    this.handGL.resize(this.width, this.height);
  }

  public render(frame: HandFrame): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    if (!this.enabled || frame.hands.length === 0) {
      this.handGL.clear();
      return;
    }

    if (this.useOutline) {
      // 1. Clean silhouette outline
      this.handGL.clear();
      for (const hand of frame.hands) {
        drawHandOutline(
          ctx,
          hand.landmarks,
          this.width,
          this.height,
          GESTURE_META[hand.gesture].color
        );
      }
    } else {
      // 1. GPU particle hand
      this.handGL.render(frame);
    }

    // 2. 2D HUD overlay
    this.drawHud(frame);
  }

  private drawHud(frame: HandFrame): void {
    const ctx = this.ctx;

    // Dual-hand laser tether
    if (frame.hands.length >= 2 && frame.dualHandDistance !== null && frame.dualHandMidpoint) {
      const a = frame.hands[0].palmCenter;
      const b = frame.hands[1].palmCenter;
      const ax = a.x * this.width;
      const ay = a.y * this.height;
      const bx = b.x * this.width;
      const by = b.y * this.height;
      const mx = frame.dualHandMidpoint.x * this.width;
      const my = frame.dualHandMidpoint.y * this.height;

      ctx.save();
      ctx.strokeStyle = 'rgba(0, 240, 255, 0.45)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.setLineDash([]);

      const label = `SPAN ${(frame.dualHandDistance * 100).toFixed(0)}u`;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = 'rgba(4, 12, 22, 0.84)';
      ctx.strokeStyle = 'rgba(0, 240, 255, 0.7)';
      ctx.lineWidth = 1;
      ctx.fillRect(mx - tw / 2 - 7, my - 10, tw + 14, 18);
      ctx.strokeRect(mx - tw / 2 - 7, my - 10, tw + 14, 18);
      ctx.fillStyle = '#00f0ff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, mx, my - 1);
      ctx.restore();
    }

    for (const hand of frame.hands) {
      this.drawHandHud(hand, frame.timestamp);
    }
  }

  private drawHandHud(hand: TrackedHand, now: number): void {
    const ctx = this.ctx;
    const meta = GESTURE_META[hand.gesture];
    const accent = meta.color;
    const lm = hand.landmarks;
    const w = this.width;
    const h = this.height;
    const minDim = Math.min(w, h);

    // Palm center rotating HUD reticle
    const pcx = hand.palmCenter.x * w;
    const pcy = hand.palmCenter.y * h;
    const spin = (now * 0.0018) % (Math.PI * 2);
    const radius = Math.max(14, Math.min(28, hand.handScale * minDim * 0.22));
    ctx.save();
    ctx.strokeStyle = `${accent}77`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(pcx, pcy, radius, spin, spin + Math.PI * 0.65);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(pcx, pcy, radius, spin + Math.PI, spin + Math.PI * 1.65);
    ctx.stroke();

    // Pinch energy bridge between thumb tip & index tip
    if (hand.pinchStrength > 0.35) {
      const tx = hand.thumbTip.x * w;
      const ty = hand.thumbTip.y * h;
      const ix = hand.indexTip.x * w;
      const iy = hand.indexTip.y * h;
      const mx = (tx + ix) * 0.5;
      const my = (ty + iy) * 0.5;

      const pinchColor = hand.isPinching ? '#00ff9d' : '#ffb800';
      ctx.strokeStyle = `${pinchColor}55`;
      ctx.lineWidth = hand.isPinching ? 7 : 4;
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(ix, iy);
      ctx.stroke();

      ctx.strokeStyle = pinchColor;
      ctx.lineWidth = hand.isPinching ? 2.4 : 1.5;
      ctx.stroke();

      const lockRadius = hand.isPinching ? 10 : 18 - hand.pinchStrength * 8;
      ctx.beginPath();
      ctx.arc(mx, my, lockRadius, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (this.showIndices) {
      ctx.font = '500 9px "JetBrains Mono", monospace';
      ctx.fillStyle = 'rgba(226, 245, 255, 0.85)';
      for (let i = 0; i < lm.length; i++) {
        ctx.fillText(String(i), lm[i].x * w + 8, lm[i].y * h - 4);
      }
    }

    // Floating wrist telemetry badge
    const wx = lm[0].x * w;
    const wy = lm[0].y * h;
    const tagX = Math.max(16, Math.min(w - 156, wx + 22));
    const tagY = Math.max(24, Math.min(h - 48, wy + 12));

    ctx.strokeStyle = `${accent}88`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(wx, wy);
    ctx.lineTo(tagX, tagY + 12);
    ctx.stroke();

    ctx.fillStyle = 'rgba(4, 11, 20, 0.84)';
    ctx.strokeStyle = `${accent}aa`;
    ctx.lineWidth = 1;
    ctx.fillRect(tagX, tagY, 138, 34);
    ctx.strokeRect(tagX, tagY, 138, 34);

    ctx.fillStyle = accent;
    ctx.fillRect(tagX, tagY, 3, 34);

    ctx.font = '700 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const handTag = hand.handedness === 'Right' ? 'R-HAND' : 'L-HAND';
    ctx.fillText(`${handTag} // ${meta.code}`, tagX + 9, tagY + 5);

    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(
      `PINCH ${Math.round(hand.pinchStrength * 100)}%  OPEN ${Math.round(hand.openness * 100)}%`,
      tagX + 9,
      tagY + 19
    );
    ctx.restore();
  }
}

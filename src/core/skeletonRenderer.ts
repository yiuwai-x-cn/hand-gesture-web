import { GESTURE_META, type HandFrame, type TrackedHand } from '../types/hand';

const HAND_CONNECTIONS: Array<[number, number]> = [
  // Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  // Palm bridge
  [5, 9],
  [9, 13],
  [13, 17],
];

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

export class SkeletonRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private width = 1;
  private height = 1;
  private dpr = 1;
  public enabled = true;
  public showIndices = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Failed to initialize 2D context for skeleton overlay.');
    }
    this.ctx = ctx;
  }

  public resize(width: number, height: number): void {
    // Keep overlay at 1x CSS pixel resolution to avoid 4x pixel fill overhead on HiDPI displays
    this.dpr = 1;
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  public render(frame: HandFrame): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    if (!this.enabled || frame.hands.length === 0) return;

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

      // Distance badge at midpoint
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
      this.drawHand(hand, frame.timestamp);
    }
  }

  private drawHand(hand: TrackedHand, now: number): void {
    const ctx = this.ctx;
    const meta = GESTURE_META[hand.gesture];
    const accent = meta.color;
    const lm = hand.landmarks;
    const w = this.width;
    const h = this.height;

    ctx.save();

    // 1. Palm energy polygon fill (very subtle holographic mesh)
    ctx.beginPath();
    const palmIndices = [0, 5, 9, 13, 17];
    palmIndices.forEach((idx, i) => {
      const px = lm[idx].x * w;
      const py = lm[idx].y * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = `${accent}14`;
    ctx.fill();

    // 2. Fast layered neon bone glow (avoids slow canvas shadowBlur)
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = `${accent}33`;
    ctx.lineWidth = 9;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(lm[a].x * w, lm[a].y * h);
      ctx.lineTo(lm[b].x * w, lm[b].y * h);
    }
    ctx.stroke();

    ctx.strokeStyle = `${accent}99`;
    ctx.lineWidth = 4;
    ctx.stroke();

    // 3. Crisp inner core skeleton line
    ctx.strokeStyle = '#e6fbff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // 4. Joint nodes and fingertip reticles
    for (let i = 0; i < lm.length; i++) {
      const px = lm[i].x * w;
      const py = lm[i].y * h;
      const isTip = FINGERTIP_INDICES.has(i);

      if (isTip) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(px, py, 6.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(px, py, 2.4, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = '#071320';
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      if (this.showIndices) {
        ctx.font = '500 9px "JetBrains Mono", monospace';
        ctx.fillStyle = 'rgba(226, 245, 255, 0.85)';
        ctx.fillText(String(i), px + 8, py - 4);
      }
    }

    // 5. Palm center rotating HUD reticle
    const pcx = hand.palmCenter.x * w;
    const pcy = hand.palmCenter.y * h;
    const spin = (now * 0.0018) % (Math.PI * 2);
    const radius = Math.max(14, Math.min(28, hand.handScale * Math.min(w, h) * 0.22));
    ctx.strokeStyle = `${accent}99`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(pcx, pcy, radius, spin, spin + Math.PI * 0.65);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(pcx, pcy, radius, spin + Math.PI, spin + Math.PI * 1.65);
    ctx.stroke();

    // 6. Pinch energy bridge between thumb tip & index tip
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

    // 7. Floating wrist telemetry badge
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

    // Accent strip
    ctx.fillStyle = accent;
    ctx.fillRect(tagX, tagY, 3, 34);

    ctx.font = '700 10px "JetBrains Mono", monospace';
    ctx.fillStyle = accent;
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

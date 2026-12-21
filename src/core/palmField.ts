import type { GesturePose } from './gestureActions';
import { clamp } from './handGeometry';

const STARDUST: Array<[number, number, number]> = [];
let seed = 0x51f15e;
function rand(): number {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return seed / 4294967296;
}
for (let i = 0; i < 86; i++) {
  STARDUST.push([rand(), clamp((rand() + rand() + rand() - 1.5) / 1.22, -1, 1), rand() * Math.PI * 2]);
}

/** Shared between modules and the on-screen hand view. */
export interface PalmAnchor {
  x: number;
  y: number;
  radius: number;
  flexibility: number;
  color: string;
  state: 'idle' | 'ready' | 'engaged' | 'denied';
  gesture: GesturePose;
}

/** A small contrast-aware label at the palm's edge, never on top of the fingertips. */
export function palmLabel(ctx: CanvasRenderingContext2D, palm: PalmAnchor, label: string, foreground: boolean): void {
  const r = palm.radius;
  const offset = Math.max(r * 1.14, r + 27);
  const left = palm.x > ctx.canvas.width - 104;
  const x = palm.x + (left ? -offset - 51 : offset);
  const y = palm.y - 9;
  ctx.save();
  ctx.fillStyle = foreground ? 'rgba(5,14,27,0.83)' : 'rgba(4,11,20,0.71)';
  ctx.strokeStyle = `${palm.color}77`;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x - 46, y, 92, 18, 4);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = foreground ? '#effaff' : palm.color;
  ctx.font = '600 10px "Space Grotesk", "Microsoft YaHei", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x, y + 9.2, 82);
  ctx.restore();
}

/** Draw the same volumetric palm at any stage scale; never bake it into a scaled thumbnail. */
export function renderPalm(
  ctx: CanvasRenderingContext2D,
  palm: PalmAnchor,
  timestamp: number,
  reduced = false,
  foreground = false
): void {
  const { x, y, radius, flexibility, color, state } = palm;
  const engaged = state === 'engaged';
  const breathe = reduced ? 0.5 : Math.sin(timestamp * 0.002 + y * 0.003) * 0.5 + 0.5;
  const contour = ctx.createRadialGradient(x - radius * 0.16, y - radius * 0.20, radius * 0.06, x, y, radius * 1.10);
  contour.addColorStop(0, engaged ? 'rgba(0,255,157,0.30)' : 'rgba(110,240,255,0.24)');
  contour.addColorStop(0.60, engaged ? 'rgba(0,255,157,0.11)' : 'rgba(0,240,255,0.075)');
  contour.addColorStop(1, 'rgba(0,240,255,0)');
  ctx.save();
  ctx.fillStyle = contour;
  ctx.beginPath();
  ctx.ellipse(x, y, radius * 1.12, radius * 0.80, flexibility * 0.20, 0, Math.PI * 2);
  ctx.fill();
  if (engaged) {
    ctx.strokeStyle = `${color}99`;
    ctx.lineWidth = 1;
    ctx.setLineDash([Math.max(2, radius * 0.20), radius * 0.12]);
    ctx.beginPath();
    ctx.ellipse(x, y, radius * 1.17 + breathe * 2, radius * 0.86, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = color;
  for (let i = 0; i < STARDUST.length; i++) {
    const [u, v] = STARDUST[i];
    // The orbital advection is an effect; the hand itself is a stable silhouette.
    const drift = reduced ? 0 : (timestamp * 0.000082 * (1 - Math.abs(v))) % 1;
    const angle = u * Math.PI * 2 + drift * Math.PI * 0.7 + Math.sin(timestamp * 0.0006 + i) * 0.025;
    const swirl = 0.49 + 0.51 * flexibility;
    const px = x + Math.cos(angle) * radius * (0.18 + 0.81 * (1 - Math.abs(v))) * swirl + Math.sin(v * 3 + i) * radius * 0.023;
    const py = y + Math.sin(angle) * radius * 0.74 * v * (1.11 - flexibility * 0.14) + Math.cos(angle) * radius * 0.058 * flexibility;
    ctx.globalAlpha = (0.21 + (i % 15 === 0 ? 0.37 : 0.24) * flexibility) * (0.87 + 0.13 * Math.sin(timestamp * 0.0017 + i));
    const dot = radius * (i % 19 === 0 ? 0.034 : i % 6 === 0 ? 0.022 : 0.014);
    ctx.beginPath();
    ctx.arc(px, py, dot, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (foreground) {
    ctx.strokeStyle = `${color}cc`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(radius * 0.89, 14), -0.67, 0.57);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, Math.max(radius * 0.89, 14), Math.PI - 0.67, Math.PI + 0.57);
    ctx.stroke();
  }
  if (state !== 'idle') {
    palmLabel(ctx, palm, state === 'engaged' ? '已锁定' : state === 'ready' ? '对齐中' : '等待退出', foreground);
  }
  ctx.restore();
}

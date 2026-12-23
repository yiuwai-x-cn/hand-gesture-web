import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, TelemetryItem } from '../types/hand';

interface BrushColor {
  id: string;
  label: string;
  css: string;
  hex: string;
  rainbow?: boolean;
}

const BRUSH_COLORS: BrushColor[] = [
  { id: 'cyan', label: '等离子青', css: '#00f0ff', hex: '#00f0ff' },
  { id: 'emerald', label: '量子绿', css: '#00ff9d', hex: '#00ff9d' },
  { id: 'magenta', label: '激光品红', css: '#ff2e93', hex: '#ff2e93' },
  { id: 'amber', label: '太阳金', css: '#ffb800', hex: '#ffb800' },
  { id: 'violet', label: '幽能紫', css: '#b366ff', hex: '#b366ff' },
  {
    id: 'rainbow',
    label: '棱镜虹光',
    css: 'linear-gradient(135deg,#00f0ff,#00ff9d,#ffb800,#ff2e93,#b366ff)',
    hex: '#00f0ff',
    rainbow: true,
  },
];

interface StrokePoint {
  x: number;
  y: number;
  color: string;
  width: number;
}

interface StrokeRecord {
  symmetry: 1 | 2 | 6;
  points: StrokePoint[];
}

interface Spark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  color: string;
}

export class AirCanvasModule implements ExperimentModule {
  public readonly id = 'air-canvas';
  public readonly code = 'MOD-03';
  public readonly title = '凌空光轨画板';
  public readonly subtitle = 'NEON AIR CANVAS';

  private root: HTMLElement | null = null;
  private drawCanvas: HTMLCanvasElement | null = null;
  private drawCtx: CanvasRenderingContext2D | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;

  private swatchBtns: HTMLButtonElement[] = [];
  private symBtns: HTMLButtonElement[] = [];
  private actionBtns: Array<{ id: string; el: HTMLButtonElement }> = [];

  private width = 1280;
  private height = 720;
  private dpr = 1;

  private colorIndex = 0;
  private symmetry: 1 | 2 | 6 = 1;
  private brushSize = 5;
  private rainbowHue = 185;
  private strokes: StrokeRecord[] = [];
  private activeStrokes = new Map<number, StrokeRecord>();
  private sparks: Spark[] = [];
  private lastVictoryColor = 0;

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth;
    this.height = container.clientHeight || window.innerHeight;
    this.activeStrokes.clear();
    this.sparks = [];

    const stage = document.createElement('div');
    stage.className = 'canvas-stage';
    this.root = stage;

    const drawCanvas = document.createElement('canvas');
    drawCanvas.className = 'air-draw-canvas';
    stage.appendChild(drawCanvas);
    this.drawCanvas = drawCanvas;
    this.drawCtx = drawCanvas.getContext('2d');

    const fxCanvas = document.createElement('canvas');
    fxCanvas.className = 'air-draw-fx';
    stage.appendChild(fxCanvas);
    this.fxCanvas = fxCanvas;
    this.fxCtx = fxCanvas.getContext('2d');

    // Right-side floating air-touchable toolbar
    const toolbar = document.createElement('div');
    toolbar.className = 'canvas-toolbar';
    toolbar.setAttribute('data-hud-control', 'true');

    toolbar.innerHTML = `<div class="dock-title">PLASMA // PALETTE</div>`;
    const swatchGrid = document.createElement('div');
    swatchGrid.className = 'swatch-grid';
    this.swatchBtns = BRUSH_COLORS.map((c, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `color-swatch${idx === this.colorIndex ? ' active' : ''}`;
      btn.style.background = c.css;
      btn.title = c.label;
      btn.addEventListener('click', () => this.selectColor(idx));
      swatchGrid.appendChild(btn);
      return btn;
    });
    toolbar.appendChild(swatchGrid);

    const symTitle = document.createElement('div');
    symTitle.className = 'dock-title';
    symTitle.textContent = 'SYMMETRY // MODE';
    toolbar.appendChild(symTitle);

    const symRow = document.createElement('div');
    symRow.className = 'toolbar-btn-row';
    symRow.style.gridTemplateColumns = 'repeat(3, 1fr)';
    const symModes: Array<{ val: 1 | 2 | 6; label: string }> = [
      { val: 1, label: '1x单笔' },
      { val: 2, label: '2x镜像' },
      { val: 6, label: '6x万花' },
    ];
    this.symBtns = symModes.map((m) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `tool-chip${this.symmetry === m.val ? ' active' : ''}`;
      btn.textContent = m.label;
      btn.dataset.sym = String(m.val);
      btn.addEventListener('click', () => this.setSymmetry(m.val));
      symRow.appendChild(btn);
      return btn;
    });
    toolbar.appendChild(symRow);

    const actTitle = document.createElement('div');
    actTitle.className = 'dock-title';
    actTitle.textContent = 'CANVAS // OPS';
    toolbar.appendChild(actTitle);

    const actRow = document.createElement('div');
    actRow.className = 'toolbar-btn-row';
    const actions = [
      { id: 'undo', label: '撤销笔迹', fn: () => this.undo() },
      { id: 'clear', label: '清空画布', fn: () => this.clearCanvas() },
      { id: 'size', label: '笔刷: 中', fn: () => this.cycleSize() },
      { id: 'export', label: '导出 PNG', fn: () => this.exportPng() },
    ];
    this.actionBtns = actions.map((a) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tool-chip';
      btn.textContent = a.label;
      btn.addEventListener('click', a.fn);
      actRow.appendChild(btn);
      return { id: a.id, el: btn };
    });
    toolbar.appendChild(actRow);

    stage.appendChild(toolbar);

    // Compact-screen toolbar toggle (hidden on desktop via CSS)
    const toolbarToggle = document.createElement('button');
    toolbarToggle.type = 'button';
    toolbarToggle.className = 'canvas-toolbar-toggle';
    toolbarToggle.setAttribute('data-hud-control', 'true');
    toolbarToggle.textContent = '画板工具';
    toolbarToggle.addEventListener('click', () => {
      const open = stage.classList.toggle('toolbar-open');
      toolbarToggle.classList.toggle('active', open);
      soundSynth.playTick(700, 0.04, 0.04);
    });
    stage.appendChild(toolbarToggle);

    container.appendChild(stage);
    this.resize(this.width, this.height);
  }

  private selectColor(idx: number): void {
    this.colorIndex = (idx + BRUSH_COLORS.length) % BRUSH_COLORS.length;
    this.swatchBtns.forEach((b, i) => b.classList.toggle('active', i === this.colorIndex));
    soundSynth.playTick(740 + this.colorIndex * 45, 0.04, 0.04);
  }

  private setSymmetry(val: 1 | 2 | 6): void {
    this.symmetry = val;
    this.symBtns.forEach((b) => b.classList.toggle('active', Number(b.dataset.sym) === val));
    soundSynth.playModeSwitch();
  }

  private cycleSize(): void {
    this.brushSize = this.brushSize === 3 ? 5 : this.brushSize === 5 ? 9 : 3;
    const sizeBtn = this.actionBtns.find((a) => a.id === 'size');
    if (sizeBtn) {
      sizeBtn.el.textContent =
        this.brushSize === 3 ? '笔刷: 细' : this.brushSize === 5 ? '笔刷: 中' : '笔刷: 粗';
    }
    soundSynth.playTick(620, 0.04, 0.04);
  }

  private undo(): void {
    if (this.strokes.length === 0) return;
    this.strokes.pop();
    this.redrawAllStrokes();
    soundSynth.playPinchRelease();
  }

  private clearCanvas(): void {
    this.strokes = [];
    this.activeStrokes.clear();
    if (this.drawCtx) {
      this.drawCtx.clearRect(0, 0, this.width, this.height);
    }
    soundSynth.playPulse();
  }

  private exportPng(): void {
    if (!this.drawCanvas) return;
    const out = document.createElement('canvas');
    out.width = this.drawCanvas.width;
    out.height = this.drawCanvas.height;
    const ctx = out.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#040811';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(this.drawCanvas, 0, 0);
    const link = document.createElement('a');
    link.download = `kinetic-air-art-${Date.now()}.png`;
    link.href = out.toDataURL('image/png');
    link.click();
    soundSynth.playModeSwitch();
  }

  private currentStrokeColor(): string {
    const def = BRUSH_COLORS[this.colorIndex];
    if (def.rainbow) {
      return `hsl(${Math.round(this.rainbowHue)}, 96%, 62%)`;
    }
    return def.hex;
  }

  private drawSegment(
    ctx: CanvasRenderingContext2D,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    color: string,
    width: number,
    symmetry: 1 | 2 | 6
  ): void {
    const cx = this.width * 0.5;
    const cy = this.height * 0.5;

    const renderSingle = (x1: number, y1: number, x2: number, y2: number): void => {
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);

      // Fast 3-layer neon glow without expensive Gaussian shadowBlur
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.14;
      ctx.lineWidth = width * 3.4;
      ctx.stroke();

      ctx.globalAlpha = 0.36;
      ctx.lineWidth = width * 1.8;
      ctx.stroke();

      ctx.globalAlpha = 0.96;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = Math.max(1.4, width * 0.58);
      ctx.stroke();
      ctx.restore();
    };

    if (symmetry === 1) {
      renderSingle(ax, ay, bx, by);
    } else if (symmetry === 2) {
      renderSingle(ax, ay, bx, by);
      renderSingle(this.width - ax, ay, this.width - bx, by);
    } else {
      // 6-fold rotational mandala around screen center
      const dx1 = ax - cx;
      const dy1 = ay - cy;
      const dx2 = bx - cx;
      const dy2 = by - cy;
      for (let k = 0; k < 6; k++) {
        const ang = (k * Math.PI * 2) / 6;
        const cos = Math.cos(ang);
        const sin = Math.sin(ang);
        const rx1 = cx + dx1 * cos - dy1 * sin;
        const ry1 = cy + dx1 * sin + dy1 * cos;
        const rx2 = cx + dx2 * cos - dy2 * sin;
        const ry2 = cy + dx2 * sin + dy2 * cos;
        renderSingle(rx1, ry1, rx2, ry2);
      }
    }
  }

  private redrawAllStrokes(): void {
    const ctx = this.drawCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.width, this.height);
    for (const stroke of this.strokes) {
      const pts = stroke.points;
      for (let i = 1; i < pts.length; i++) {
        const prev = pts[i - 1];
        const curr = pts[i];
        this.drawSegment(ctx, prev.x, prev.y, curr.x, curr.y, curr.color, curr.width, stroke.symmetry);
      }
    }
  }

  public update(frame: HandFrame): void {
    if (!this.drawCtx || !this.fxCtx) return;

    this.rainbowHue = (this.rainbowHue + frame.dt * 95) % 360;

    // Reset air hover styling on toolbar buttons
    this.swatchBtns.forEach((b) => b.classList.remove('air-hover'));
    this.symBtns.forEach((b) => b.classList.remove('air-hover'));
    this.actionBtns.forEach((a) => a.el.classList.remove('air-hover'));

    const activeIds = new Set<number>();

    for (const hand of frame.hands) {
      activeIds.add(hand.id);
      const px = hand.cursor.x * this.width;
      const py = hand.cursor.y * this.height;

      // Victory cycles palette color
      if (hand.gesture === 'VICTORY' && frame.timestamp - this.lastVictoryColor > 950) {
        this.lastVictoryColor = frame.timestamp;
        this.selectColor(this.colorIndex + 1);
      }

      // Check air-touch interaction with right-side toolbar
      let overToolbar = false;
      const checkBtn = (el: HTMLElement, onPinch: () => void): boolean => {
        const rect = el.getBoundingClientRect();
        if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
          el.classList.add('air-hover');
          if (hand.pinchJustStarted) onPinch();
          return true;
        }
        return false;
      };

      for (let i = 0; i < this.swatchBtns.length; i++) {
        if (checkBtn(this.swatchBtns[i], () => this.selectColor(i))) {
          overToolbar = true;
          break;
        }
      }
      if (!overToolbar) {
        for (const btn of this.symBtns) {
          const val = Number(btn.dataset.sym) as 1 | 2 | 6;
          if (checkBtn(btn, () => this.setSymmetry(val))) {
            overToolbar = true;
            break;
          }
        }
      }
      if (!overToolbar) {
        for (const act of this.actionBtns) {
          if (checkBtn(act.el, () => act.el.click())) {
            overToolbar = true;
            break;
          }
        }
      }

      // Drawing trigger: Pinch OR Point (when not over toolbar)
      const shouldDraw = !overToolbar && (hand.isPinching || hand.gesture === 'POINT');

      if (shouldDraw) {
        let stroke = this.activeStrokes.get(hand.id);
        const color = this.currentStrokeColor();
        const speed = Math.hypot(hand.velocity.x, hand.velocity.y);
        const dynamicWidth = Math.max(2, this.brushSize * (1.25 - Math.min(0.55, speed * 0.35)));

        if (!stroke) {
          stroke = {
            symmetry: this.symmetry,
            points: [{ x: px, y: py, color, width: dynamicWidth }],
          };
          this.activeStrokes.set(hand.id, stroke);
          this.strokes.push(stroke);
          soundSynth.playTick(880, 0.03, 0.03);
        } else {
          const lastPt = stroke.points[stroke.points.length - 1];
          const moveDist = Math.hypot(px - lastPt.x, py - lastPt.y);
          if (moveDist > 2.2) {
            const nextPt: StrokePoint = { x: px, y: py, color, width: dynamicWidth };
            stroke.points.push(nextPt);
            this.drawSegment(
              this.drawCtx,
              lastPt.x,
              lastPt.y,
              nextPt.x,
              nextPt.y,
              color,
              dynamicWidth,
              stroke.symmetry
            );

            // Emit subtle plasma sparks
            if (Math.random() < 0.55) {
              this.sparks.push({
                x: px,
                y: py,
                vx: (Math.random() - 0.5) * 90,
                vy: (Math.random() - 0.5) * 90,
                life: 0.45 + Math.random() * 0.25,
                color,
              });
            }
          }
        }
      } else {
        this.activeStrokes.delete(hand.id);
      }
    }

    for (const id of this.activeStrokes.keys()) {
      if (!activeIds.has(id)) {
        this.activeStrokes.delete(id);
      }
    }

    // Render FX layer: symmetry guide lines, brush preview reticle & sparks
    this.renderFx(frame);
  }

  private renderFx(frame: HandFrame): void {
    const ctx = this.fxCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle symmetry axis guides
    ctx.save();
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.14)';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 7]);
    const cx = this.width * 0.5;
    const cy = this.height * 0.5;
    if (this.symmetry === 2) {
      ctx.beginPath();
      ctx.moveTo(cx, 70);
      ctx.lineTo(cx, this.height - 50);
      ctx.stroke();
    } else if (this.symmetry === 6) {
      const r = Math.min(this.width, this.height) * 0.42;
      for (let k = 0; k < 3; k++) {
        const ang = (k * Math.PI) / 3;
        ctx.beginPath();
        ctx.moveTo(cx - Math.cos(ang) * r, cy - Math.sin(ang) * r);
        ctx.lineTo(cx + Math.cos(ang) * r, cy + Math.sin(ang) * r);
        ctx.stroke();
      }
    }
    ctx.restore();

    // Update & render sparks
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const s = this.sparks[i];
      s.x += s.vx * frame.dt;
      s.y += s.vy * frame.dt;
      s.life -= frame.dt;
      if (s.life <= 0) {
        this.sparks.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.fillStyle = s.color;
      ctx.globalAlpha = Math.min(1, s.life * 1.8);
      ctx.beginPath();
      ctx.arc(s.x, s.y, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Floating brush tip preview ring
    const previewColor = this.currentStrokeColor();
    for (const hand of frame.hands) {
      const px = hand.cursor.x * this.width;
      const py = hand.cursor.y * this.height;
      const drawing = hand.isPinching || hand.gesture === 'POINT';
      ctx.save();
      ctx.strokeStyle = drawing ? previewColor : 'rgba(200, 238, 255, 0.65)';
      ctx.lineWidth = drawing ? 2.4 : 1.4;
      ctx.beginPath();
      ctx.arc(px, py, drawing ? this.brushSize + 5 : this.brushSize + 10, 0, Math.PI * 2);
      ctx.stroke();
      if (drawing) {
        ctx.fillStyle = previewColor;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(2.5, this.brushSize * 0.6), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }

  public resize(width: number, height: number): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.25);
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);

    if (this.drawCanvas && this.drawCtx) {
      this.drawCanvas.width = Math.round(this.width * this.dpr);
      this.drawCanvas.height = Math.round(this.height * this.dpr);
      this.drawCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      this.redrawAllStrokes();
    }
    if (this.fxCanvas && this.fxCtx) {
      this.fxCanvas.width = Math.round(this.width * this.dpr);
      this.fxCanvas.height = Math.round(this.height * this.dpr);
      this.fxCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    }
  }

  public unmount(): void {
    this.root?.remove();
    this.root = null;
    this.drawCanvas = null;
    this.drawCtx = null;
    this.fxCanvas = null;
    this.fxCtx = null;
    this.activeStrokes.clear();
  }

  public getGuide(): GestureGuideItem[] {
    return [
      { gesture: '捏合/食指', action: '在空中绘制发光霓虹光轨（支持双手同画）' },
      { gesture: '张开/握拳', action: '抬笔悬停移动，不会留下多余杂线' },
      { gesture: '剪刀手', action: '快速循环切换等离子霓虹画笔颜色' },
      { gesture: '右侧栏', action: '可隔空捏合或点击切换 6x 曼陀罗对称 / 导出作品' },
    ];
  }

  public getTelemetry(): TelemetryItem[] {
    return [
      { label: '当前笔色', value: BRUSH_COLORS[this.colorIndex].label },
      { label: '对称模式', value: `${this.symmetry}x SYM` },
      { label: '笔迹段数', value: String(this.strokes.length) },
      { label: '画笔状态', value: this.activeStrokes.size > 0 ? 'DRAWING' : 'HOVER' },
    ];
  }
}

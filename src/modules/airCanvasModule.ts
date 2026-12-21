import { DuetControl } from '../core/duetControl';
import { advanceHold, idleHold, type HoldState } from '../core/gestureActions';
import { clamp } from '../core/handGeometry';
import { renderPalm, type PalmAnchor } from '../core/palmField';
import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, StageNotice, TelemetryItem, TrackedHand, Vec2, Vec3 } from '../types/hand';

export type BrushStyle = 'ink' | 'bead' | 'ribbon';
export interface CanvasLook {
  color: string;
  state: PalmAnchor['state'];
  action: string;
  context: 'canvas' | 'tool' | 'rest' | 'hand';
}
type ToolKind = 'pen' | 'energy' | 'eraser';

interface Stroke {
  id: number; color: string; width: number; style: BrushStyle; symmetry: 1 | 2 | 6; radius: number;
  points: Array<{ x: number; y: number; color: string; width: number; pressure: number }>;
  line: Path2D[]; ribbon: Path2D[]; first: boolean;
}
interface Spark { x: number; y: number; vx: number; vy: number; life: number; maxLife: number; color: string; size: number }
interface HandState { latest: TrackedHand | null; seenAt: number; source: 'pen' | 'energy' | 'eraser' | null; pinch: HoldState; holdUntil: number; started: boolean; effect: string; color: string; state: PalmAnchor['state']; x: number; y: number; previous: Vec2; extent: number; workId: number }
interface LedgerLine { x: number; y: number; vx: number; vy: number; color: string; width: number; length: number }
interface SavedBlank { type: 'clear'; strokes: Stroke[] }
interface SavedErased { type: 'erase'; index: number; strokes: Stroke[] }

const BRUSH_COLORS = [
  { id: 'cyan', label: '电蓝', css: '#47d8f5', hex: '#47d8f5' },
  { id: 'mint', label: '薄荷', css: '#8af2c4', hex: '#8af2c4' },
  { id: 'amber', label: '琥珀', css: '#ffc16c', hex: '#ffc16c' },
  { id: 'rose', label: '珊瑚', css: '#ff8b9a', hex: '#ff8b9a' },
];

/** Committed strokes stay visible. Preview, live embers, hover and symmetry guides never enter the export. */
export class AirCanvasModule implements ExperimentModule {
  public readonly id = 'air-canvas';
  public readonly code = 'MOD-03';
  public readonly title = '凌空画板';
  public readonly subtitle = 'AIR STUDIO';
  private root: HTMLElement | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;
  private width = 1280;
  private height = 720;
  private dpr = 1;
  private colorIndex = 0;
  private tool: ToolKind = 'pen';
  private brushSize = 5;
  private brushStyle: BrushStyle = 'ink';
  private symmetry: 1 | 2 | 6 = 1;
  private strokes: Stroke[] = [];
  private active = new Map<number, HandState>();
  private placed = new Map<number, PalmAnchor>();
  private sparks: Spark[] = [];
  private ledger: LedgerLine[] = [];
  private history: Array<SavedBlank | SavedErased> = [];
  private workSequence = 0;
  private works = 0;
  private eraserX = -1;
  private eraserY = -1;
  private finger: { x: number; y: number } | null = null;
  private lastVictory = -Infinity;
  private reduced = false;
  private foreground = true;
  private notice: StageNotice | null = null;
  private guideTarget = 0;
  private buttons: Array<{ id: string; el: HTMLButtonElement; action: () => void }> = [];
  private swatchBtns: HTMLButtonElement[] = [];
  private clock: HTMLButtonElement | null = null;
  private labelEl: HTMLElement | null = null;
  private tipsEl: HTMLElement | null = null;
  private duet = new DuetControl({ minSpan: 0.28, maxSpan: 0.79, allow: (a: Vec3[], b: Vec3[]) => Math.abs(a[0].x - b[0].x) > 0.25 && Math.abs(a[0].x - b[0].x) < 0.77 && Math.abs(a[0].y - b[0].y) < 0.32 });

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth; this.height = container.clientHeight || window.innerHeight;
    this.strokes = []; this.active.clear(); this.placed.clear(); this.sparks = []; this.ledger = []; this.history = []; this.works = 0; this.workSequence = 0;
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const root = document.createElement('div'); this.root = root; root.className = 'canvas-stage';
    const canvas = document.createElement('canvas'); canvas.className = 'air-draw-canvas'; canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', '已提交的凌空画作'); root.appendChild(canvas);
    this.canvas = canvas; this.ctx = canvas.getContext('2d');
    const fx = document.createElement('canvas'); fx.className = 'air-draw-fx'; fx.setAttribute('aria-hidden', 'true'); root.appendChild(fx); this.fxCanvas = fx; this.fxCtx = fx.getContext('2d');
    const toolbar = document.createElement('aside'); toolbar.className = 'canvas-toolbar'; toolbar.dataset.hudControl = 'true';
    toolbar.innerHTML = `<div class="studio-head"><span class="eyebrow">MODULE 03 / AIR STUDIO</span><span class="studio-works">作品 00</span></div><div class="studio-status" role="status"></div><div class="studio-panel"><div class="studio-label">笔色 / PAINT</div><div class="swatch-grid"></div></div><div class="studio-panel"><button type="button" class="tool-chip studio-wide" data-tool="color">换色 · 剪刀手</button><button type="button" class="tool-chip studio-wide" data-tool="style">笔触：光墨</button></div><div class="studio-panel"><div class="studio-label">落笔 / UTENSIL</div><div class="tool-row"><button type="button" class="tool-chip" data-tool="pen" aria-pressed="true">一指落笔</button><button type="button" class="tool-chip" data-tool="energy" aria-pressed="false">捏合供能</button><button type="button" class="tool-chip" data-tool="eraser" aria-pressed="false">橡皮擦除</button></div><div class="tool-row"><button type="button" class="tool-chip" data-tool="size">笔径 · 中</button><button type="button" class="tool-chip" data-tool="sym">形态 · 单笔</button><button type="button" class="tool-chip" data-tool="copy">导出可见作品</button></div></div><div class="studio-panel studio-footer"><button type="button" class="tool-chip" data-tool="undo">撤销</button><button type="button" class="tool-chip" data-tool="clear">清空</button><button type="button" class="tool-chip" data-tool="finish">完成并落印</button><button type="button" class="tool-chip" data-tool="reset">新画布</button></div>`;
    root.appendChild(toolbar);
    this.tipsEl = document.createElement('p'); this.tipsEl.className = 'studio-tips'; toolbar.appendChild(this.tipsEl);
    this.labelEl = toolbar.querySelector('.studio-status'); this.clock = toolbar.querySelector('.studio-works');
    for (const [id, action] of Object.entries({
      color: () => this.selectColor(this.colorIndex + 1), style: () => this.cycleStyle(), pen: () => this.setTool('pen'), energy: () => this.setTool('energy'), eraser: () => this.setTool('eraser'),
      size: () => this.cycleSize(), sym: () => this.cycleSymmetry(), undo: () => this.undo(), clear: () => { if (this.strokes.length || this.sparks.length) this.saveBlank(); this.clearCanvas(); }, finish: () => this.finish(), copy: () => this.exportPng(), reset: () => this.clearCanvas(),
    })) {
      const el = toolbar.querySelector<HTMLButtonElement>(`[data-tool="${id}"]`); if (!el) continue;
      el.addEventListener('click', () => action()); this.buttons.push({ id, el, action });
    }
    const swatch = toolbar.querySelector('.swatch-grid')!;
    this.swatchBtns = BRUSH_COLORS.map((c, i) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'color-swatch'; b.dataset.color = c.id; b.style.background = c.css; b.title = c.label; b.setAttribute('aria-label', c.label); b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => this.selectColor(i)); swatch.appendChild(b); return b; });
    container.appendChild(root);
    this.measureAndPaint(); this.paintControls(true);
    this.setFeedback('一指落笔 · 捏合供能 · 张开手掌抬笔。'); this.paintControls(true);
  }
  private say(text: string): void { if (this.labelEl) this.labelEl.textContent = text; }
  private setFeedback(text: string): void { this.say(text); }
  private paintControls(skipStyle = false): void {
    this.swatchBtns.forEach((b, i) => { const on = i === this.colorIndex; b.classList.toggle('active', on); b.setAttribute('aria-pressed', String(on)); b.style.backgroundColor = BRUSH_COLORS[i].css; });
    for (const item of this.buttons) {
      const { id, el } = item;
      el.classList.toggle('active', id === this.tool && id !== 'pen');
      if (['pen', 'energy', 'eraser'].includes(id)) el.setAttribute('aria-pressed', String(id === this.tool));
      if (id === 'size') el.textContent = `笔径 · ${this.brushSize === 3 ? '细' : this.brushSize === 5 ? '中' : '粗'}`;
      if (id === 'sym') el.textContent = `形态 · ${this.symmetry === 1 ? '单笔' : this.symmetry === 2 ? '镜像' : '万花'}`;
      if (!skipStyle && id === 'style') el.textContent = `笔触 · ${this.brushStyle === 'ink' ? '光墨' : this.brushStyle === 'bead' ? '粒子' : '丝带'}`;
      if (id === 'undo') el.disabled = this.strokes.length === 0 && this.history.length === 0;
      if (id === 'finish') el.disabled = this.strokes.length === 0;
    }
    if (this.clock) this.clock.textContent = `作品 ${String(Math.max(this.works, this.strokes.length ? 1 : 0)).padStart(2, '0')} / 印 ${String(this.works).padStart(2, '0')}`;
  }
  private measureAndPaint(): void {
    const compact = window.innerWidth < 1050 || window.innerHeight < 640;
    this.dpr = Math.min(window.devicePixelRatio || 1, compact ? 1 : 1.5);
    for (const [el, ctx] of [[this.canvas, this.ctx], [this.fxCanvas, this.fxCtx]] as const) { if (!el || !ctx) continue; el.width = Math.round(this.width * this.dpr); el.height = Math.round(this.height * this.dpr); ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); }
    this.rebuildStable();
  }
  private chooseColor(): string { return BRUSH_COLORS[this.colorIndex].hex; }
  private selectColor(index: number): void { this.colorIndex = (index + BRUSH_COLORS.length) % BRUSH_COLORS.length; this.paintControls(); soundSynth.playTick(663 + this.colorIndex * 33, .04, .027, 0, 'swatch'); this.say(`颜色：${BRUSH_COLORS[this.colorIndex].label}。旧笔迹保留原色。`); }
  private setTool(tool: ToolKind): void { if (tool === 'eraser') this.commitAll(); this.tool = tool; this.say(tool === 'pen' ? '一指落笔，手掌翻离会抬笔；捏合不绘制。' : tool === 'energy' ? '捏合才有笔迹。双掌保持后开合，可给当前画作添加能量纹。' : '单指划选并擦除相交笔迹；松开提交。'); this.paintControls(); }
  private cycleSize(): void { this.brushSize = this.brushSize === 3 ? 5 : this.brushSize === 5 ? 9 : 3; this.paintControls(); this.say(`笔径：${this.brushSize}px`); }
  private cycleStyle(): void { this.brushStyle = this.brushStyle === 'ink' ? 'bead' : this.brushStyle === 'bead' ? 'ribbon' : 'ink'; this.paintControls(); this.say(`笔触：${this.brushStyle === 'ink' ? '光墨' : this.brushStyle === 'bead' ? '粒子' : '丝带'}。切换只影响之后的新笔画。`); }
  private cycleSymmetry(): void { this.symmetry = this.symmetry === 1 ? 2 : this.symmetry === 2 ? 6 : 1; this.paintControls(); const label = this.symmetry === 1 ? '单笔' : this.symmetry === 2 ? '左右镜像' : '六重旋转'; soundSynth.playModeSwitch(0, 'symmetry'); this.say(`新笔画将按「${label}」生成；已有笔画保持不动。`); }
  private saveBlank(): void { if (!this.strokes.length && !this.history.length) return; this.history.push({ type: 'clear', strokes: [...this.strokes] }); this.history.splice(12); }
  private clearCanvas(): void { this.sparks = []; this.eraseting = false; this.ledger = []; this.rebuildStable(); this.paintControls(true); }
  private eraseting = false;
  private undo(): void {
    this.commitAll();
    if (!this.strokes.length && !this.history.length) return;
    if (this.strokes.length && !this.history.length) { this.saveBlank(); this.clearCanvas(); this.say('已撤回上一笔。再按一次可恢复。'); return; }
    const h = this.history.pop();
    if (!h) return;
    if (h.type === 'clear') { this.strokes = h.strokes; this.rebuildStable(); this.say('已恢复之前的重做笔迹。'); }
    else {
      this.rebuildStable(); this.drawStroke(h.strokes[h.index]); this.say('已恢复此前擦掉的笔迹。');
    }
    this.paintControls(true);
  }
  private finish(): void {
    this.commitAll();
    if (!this.strokes.length) { this.notice = { title: '还没有可落印的笔迹', detail: '一指或捏合在画布内书写，松开即一印。重试不需要清理已画内容。', tone: 'warn' }; return; }
    this.works++; this.saveBlank(); this.ledger = [];
    for (let i = 0; i < 26; i++) { const a = i * 2.4; this.ledger.push({ x: this.width * .5 + Math.cos(a) * (16 + i * 2.2), y: this.height * .5 + Math.sin(a) * 12, vx: Math.cos(a + .8) * (16 + i % 7) * 1.5, vy: -14 + (i % 7) * 5, color: BRUSH_COLORS[(i + this.colorIndex) % 4].hex, width: 1 + (i % 3) * .35, length: 12 + (i % 5) * 4 }); }
    this.paintControls(true); soundSynth.playModeSwitch(0, 'stamp'); this.notice = { title: `第 ${String(this.works).padStart(2, '0')} 印 · 新画布已打开`, detail: `保留了 ${this.strokes.length} 笔。上一幅可通过撤销取回。`, tone: 'success' };
  }
  private exportPng(): void {
    this.commitAll();
    if (!this.canvas || !this.strokes.length) { this.notice = { title: '没有可导出的笔迹', detail: '先落一笔，再用「导出可见作品」。', tone: 'warn' }; return; }
    // Clone the clean committed pixels only; UI, reticles, guides and sparks stay out of the picture.
    const output = document.createElement('canvas'); output.width = this.canvas.width; output.height = this.canvas.height; const ctx = output.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#08111d'; ctx.fillRect(0, 0, output.width, output.height); const wash = ctx.createRadialGradient(output.width * .53, output.height * .48, 0, output.width * .53, output.height * .48, output.width * .62);
    wash.addColorStop(0, '#142e3e'); wash.addColorStop(.65, '#0b1726'); wash.addColorStop(1, '#060d18'); ctx.fillStyle = wash; ctx.fillRect(0, 0, output.width, output.height); ctx.drawImage(this.canvas, 0, 0);
    this.notice = { title: `准备导出 ${this.strokes.length} 笔`, detail: '深色底上的成品；不含界面和手势线。', tone: 'success' };
    output.toBlob(blob => {
      if (!blob) { this.notice = { title: '导出未完成', detail: '当前画布未能生成图像，保留原稿。', tone: 'warn' }; return; }
      const url = URL.createObjectURL(blob), link = document.createElement('a'); link.href = url; link.download = `air-studio-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.png`; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      soundSynth.playModeSwitch(0, 'export');
    }, 'image/png');
  }
  private commitAll(): void {
    for (const hand of this.active.values()) {
      if (!hand.started) continue;
      hand.started = false;
      if (hand.source === 'pen') this.activatePath(hand);
      hand.source = null;
    }
  }
  private activatePath(h: HandState): void {
    const path = this.strokes.find(s => s.id === h.workId); if (!path) return;
    // Cancel false starts. Letting go beyond the canvas counts as a finish, never as a save of a 1px speck.
    if (h.extent < 5.5) {
      this.strokes = this.strokes.filter(s => s.id !== h.workId); this.rebuildStable(); h.effect = '笔尖未达到移动门槛 · 不落墨'; soundSynth.playDenied(0, 'speck');
    } else { this.saveBlank(); this.rebuildStable(); h.effect = h.extent > 195 ? '已松开 · 这一笔保留，完成可落印' : '已松开 · 这一笔保留，完成可落印'; soundSynth.playPinchRelease((h.latest?.cursor.x ?? .5) * 2 - 1, 'stroke'); }
    this.paintControls(true);
  }
  private beginPen(hand: HandState, x: number, y: number, powerPen: boolean): void {
    const s: Stroke = { id: ++this.workSequence, color: this.chooseColor(), style: powerPen ? 'ribbon' : this.brushStyle, width: powerPen ? this.brushSize + 0.6 : this.brushSize, symmetry: this.symmetry, radius: powerPen ? 24 : 30, points: [], line: Array.from({ length: this.symmetry }, () => new Path2D()), ribbon: Array.from({ length: this.symmetry }, () => new Path2D()), first: true };
    s.points.push({ x, y, color: s.color, width: s.width, pressure: powerPen ? 1 : .52 });
    this.strokes.push(s); hand.workId = s.id; hand.extent = 0; hand.previous = { x, y }; hand.x = x; hand.y = y; hand.started = true;
    this.say(powerPen ? '捏合供能 · 笔迹带更大笔径和流光，松开完成' : '一指书写 · 松开完成；捏合可切换为供能');
  }
  private drawStroke(s: Stroke, ctx = this.ctx!, live = false, from = 0): void {
    if (!ctx || s.points.length < 2) return;
    const cx = this.width * .5, cy = this.height * .5;
    for (let tile = 0; tile < s.symmetry; tile++) {
      const a = (s.symmetry === 6 ? tile * Math.PI / 3 : 0), cos = Math.cos(a), sin = Math.sin(a), mirror = s.symmetry === 2 && tile === 1;
      const project = (x: number, y: number): [number, number] => {
        const dx = mirror ? -(x - cx) : x - cx, dy = y - cy; return [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos];
      };
      ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.strokeStyle = s.style === 'ribbon' ? '#b2f6e9' : s.color; ctx.globalAlpha = s.style === 'ribbon' ? .26 : .30; ctx.lineWidth = s.width * (s.style === 'ribbon' ? 1.05 : 1.33); ctx.stroke(s.line[tile]);
      ctx.strokeStyle = s.color; ctx.globalAlpha = s.style === 'ribbon' ? .85 : .96; ctx.lineWidth = s.style === 'ribbon' ? s.width * .57 : s.width * .77; ctx.stroke(s.line[tile]);
      ctx.strokeStyle = '#effff9'; ctx.globalAlpha = s.style === 'ink' ? .44 : s.style === 'ribbon' ? .52 : .72; ctx.lineWidth = Math.max(.57, s.width * .146); ctx.stroke(s.line[tile]);
      if (s.style === 'ribbon') {
        ctx.globalAlpha = .34; ctx.strokeStyle = '#c9fff5'; ctx.lineWidth = Math.max(.8, s.width * .19); ctx.stroke(s.ribbon[tile]);
      }
      if (live) for (let i = from; i < s.points.length; i += s.style === 'bead' ? 1 : 1) {
        if (s.style !== 'bead' && i % 4 !== 0) continue;
        const p = s.points[i], [px, py] = project(p.x, p.y); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.translate(px, py);
        // One sphere-like bright bead per sampled point gives a particle brush with real dot spacing.
        ctx.fillStyle = colorAlpha(p.color, s.style === 'bead' ? .75 : .21); ctx.beginPath(); ctx.arc(0, 0, s.width * (s.style === 'bead' ? .95 : .69), 0, Math.PI * 2); ctx.fill();
        if (s.style === 'bead') { ctx.fillStyle = '#f1fff8'; ctx.globalAlpha = .63; ctx.beginPath(); ctx.arc(-s.width * .14, -s.width * .18, Math.max(.9, s.width * .24), 0, Math.PI * 2); ctx.fill(); }
        ctx.setTransform(1, 0, 0, 1, 0, 0);
      }
      ctx.restore();
    }
  }
  private rebuildStable(): void {
    const ctx = this.ctx; if (!ctx) return;
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, this.canvas?.width ?? 0, this.canvas?.height ?? 0); ctx.restore();
    for (const s of this.strokes) {
      const cx = this.width * .5, cy = this.height * .5;
      const make = (mirrored: boolean, tile: number, path: Path2D): void => {
        const a = (s.symmetry === 6 ? tile * Math.PI / 3 : 0), cos = Math.cos(a), sin = Math.sin(a);
        for (let i = 0; i < s.points.length; i++) {
          const p = s.points[i], dx = mirrored ? -(p.x - cx) : p.x - cx, dy = p.y - cy, x = cx + dx * cos - dy * sin, y = cy + dx * sin + dy * cos;
          if (i === 0) path.moveTo(x, y); else path.lineTo(x, y);
        }
      };
      for (let tile = 0; tile < s.symmetry; tile++) { s.line[tile] = new Path2D(); s.ribbon[tile] = new Path2D(); const mirrored = s.symmetry === 2 && tile === 1; make(mirrored, tile, s.line[tile]); }
      this.drawStroke(s);
    }
  }
  private appendPoint(s: Stroke, x: number, y: number, pressure: number): void {
    const p = s.points[s.points.length - 1]; const dx = x - p.x, dy = y - p.y, d = Math.hypot(dx, dy);
    if (d < 2.0) return;
    if (d > 24) return; // a single distant jump shouldn't connect two separate gestures
    const cx = this.width * .5, cy = this.height * .5, width = s.width * (0.72 + pressure * .30);
    const map = (x0: number, y0: number, tile: number): Vec2 => { const dx0 = s.symmetry === 2 && tile === 1 ? -(x0 - cx) : x0 - cx, a = s.symmetry === 6 ? (tile - 1) * Math.PI / 3 : 0; return { x: cx + dx0 * Math.cos(a) - (y0 - cy) * Math.sin(a), y: cy + dx0 * Math.sin(a) + (y0 - cy) * Math.cos(a) }; };
    for (let tile = 0; tile < s.symmetry; tile++) {
      const prev = map(p.x, p.y, tile), current = map(x, y, tile), shift = s.style === 'ribbon' ? .48 + .23 * tile : 0;
      for (const path of [s.line[tile], s.ribbon[tile]]) {
        if (s.style !== 'ribbon' && path === s.ribbon[tile]) continue;
        if (path === s.ribbon[tile] && !this.reduced) {
          // Ribbon = main strand plus two fine offset filaments. Hidden for reduced motion/visual clutter.
          for (const sign of [-.62, .62]) { path.moveTo(prev.x + dx * shift + sign * width * .62, prev.y + dy * shift); path.lineTo(current.x + dx * shift + sign * width * .62, current.y + dy * shift); }
        } else { path.moveTo(prev.x, prev.y); path.lineTo(current.x, current.y); }
      }
    }
    s.points.push({ x, y, color: s.color, width, pressure });
  }

  public update(frame: HandFrame): void {
    if (!this.ctx || !this.fxCtx || !this.root) return;
    const dt = Math.min(.05, frame.dt);
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const present = new Set<number>();
    for (const hand of frame.hands) {
      present.add(hand.trackingId);
      const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height;
      let s = this.active.get(hand.trackingId);
      if (!s) { s = { latest: hand, seenAt: frame.timestamp, source: null, pinch: idleHold(), holdUntil: -Infinity, started: false, effect: '', color: this.chooseColor(), state: 'idle', x, y, previous: { x, y }, extent: 0, workId: 0 }; this.active.set(hand.trackingId, s); }
      s.latest = hand; s.seenAt = frame.timestamp;
    }
    const two = frame.hands.length === 2;
    const openHands = frame.hands.filter(h => h.gesture === 'OPEN_PALM' && !this.active.get(h.trackingId)?.started);
    const group = two && openHands.length === 2 ? openHands : [];
    // In the tool controls, only a deliberate bilateral check enters a duet. Single-hand drawing holds the pen independently.
    this.finger = frame.hands.length === 1 ? { x: frame.hands[0].cursor.x * this.width, y: frame.hands[0].cursor.y * this.height } : null;
    const cursorTool = this.finger ? (document.elementFromPoint(this.finger.x, this.finger.y) as HTMLElement | null) : null;
    const overBar = cursorTool?.closest('[data-hud-control="true"]') as HTMLElement | null;
    this.guideTarget = overBar && frame.hands.length === 1 ? frame.hands[0].trackingId : 0;
    this.placed.clear();
    const priorDuet = this.duet.current.state;
    const pairAllowed = group.length === 2 && priorDuet === 'ready' && (this.strokes.length || this.ledger.length > 0 || this.pairVisibleAt + 1600 < frame.timestamp);
    const step = this.duet.update(group.length === 2 ? group[0].landmarks : null, group.length === 2 ? group[1].landmarks : null, frame.timestamp, !pairAllowed);
    // A pair has to be held in the workspace. Toolbar and uncooperative gestures cancel it.
    if (step?.state === 'engaged') {
      this.pairVisibleAt = frame.timestamp;
      if (!this.strokes.length) { this.say('先画一笔，让能量纹凝在所有已提交的笔迹上。'); this.notice = { title: '还需要一幅画', detail: '放开双掌，先画一笔。保持双掌相对可将所有笔迹转为「星图」。', tone: 'info' }; }
      else soundSynth.stageTone({ x: (this.duet.current.a.x + this.duet.current.b.x) * .5, y: .5, radius: 26, flexibility: 1, color: '#9bf9d6', state: 'engaged', gesture: 'OPEN_PALM' }, 'lock', .72);
    }
    if (step?.state === 'released') this.notice = { title: '星图已保留', detail: '这一轮共鸣生成的各道曲线仍然可见，可直接导出。', tone: 'success' };
    const ds = step?.state ?? (priorDuet === 'engaged' ? (group.length === 2 ? 'engaged' : 'cancelled') : 'waiting');
    const linked = ds === 'engaged';
    for (const hand of frame.hands) {
      const s = this.active.get(hand.trackingId)!; const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height;
      const overTool = this.guideTarget === hand.trackingId;
      s.previous = { x: s.x, y: s.y }; s.x = x; s.y = y;
      if (linked && hand.gesture === 'OPEN_PALM') { s.effect = '共作模式 · 开合双手，绘制星图'; s.state = 'engaged'; s.color = '#94ffdc'; s.x = x; s.y = y; continue; }
      const activeAt = frame.timestamp - s.seenAt;
      if (activeAt > 0) {
        if (s.started) { if (s.source === 'pen') this.activatePath(s); s.started = false; s.source = null; }
        s.pinch.active = false; s.source = null; s.state = 'idle'; s.effect = activeAt > 270 ? '追踪断开 · 当前笔画已收笔' : s.effect; continue;
      }
      const down = this.tool === 'energy' || hand.isPinching;
      const phase = advanceHold(s.pinch, down && !linked && !overTool && hand.gesture !== 'FIST', frame.timestamp, hand.pinchJustStarted);
      if (hand.isPinching && hand.gesture === 'FIST') s.effect = '握拳不落笔 · 依次张开';
      if (s.pinch.active && hand.isPinching) {
        if (!down || overTool || linked || hand.gesture === 'FIST') { s.pinch.active = false; s.pinch.engaged = false; s.pinch.cancelled = true; }
      }
      if (s.started && (linked || (s.source === 'pen' ? hand.gesture !== 'POINT' || hand.isPinching || overTool : !down || overTool))) {
        this.finishCurrent(s, hand, linked ? '双掌共作接管' : overTool ? '移至工具区 · 已收笔' : '抬手 · 当前笔画已保留');
      }
      if (s.started && s.source === 'pen') {
        const stroke = this.strokes.find(st => st.id === s.workId);
        if (stroke && phase !== 'hold') { s.x = x; s.y = y; const prev = stroke.points[stroke.points.length - 1]; const d = Math.hypot(x - prev.x, y - prev.y); if (d >= 2.0 && d <= 24) { this.appendPoint(stroke, x, y, .53); this.drawStroke(stroke, this.ctx, false); s.extent += d; if (!this.reduced && this.sparks.length < 150) this.emitSpark(hand.cursor.x, hand.cursor.y, stroke.color); } s.effect = s.extent < 5.5 ? '在画布内移动，超过起步距离才落墨' : '一指书写 · 松开完成'; s.color = stroke.color; s.state = 'engaged'; }
        else if (!stroke) s.started = false;
      } else if (s.started && s.source === 'energy') {
        const stroke = this.strokes.find(st => st.id === s.workId);
        if (stroke && phase !== 'hold') { s.x = x; s.y = y; this.appendPoint(stroke, x, y, 1); this.drawStroke(stroke, this.ctx, false); s.extent += Math.hypot(x - s.previous.x, y - s.previous.y); s.effect = phase === 'cancelled' ? '供能松开 · 已保留前段光迹' : '捏合供能 · 带流光笔触'; s.color = stroke.color; s.state = 'engaged'; }
        else if (!stroke) s.started = false;
      }
      if (!s.started) {
        if (linked && hand.gesture === 'OPEN_PALM') continue;
        s.state = 'idle'; s.effect = ''; s.color = this.chooseColor();
        // A quick stylus gesture can begin before the click hold threshold; it still needs a valid pressed state.
        if (this.tool === 'pen' && hand.gesture === 'POINT' && !hand.isPinching && !overTool && !s.pinch.cancelled && hand.fingerCurls[2] > .20) {
          if (!s.pinch.active) { s.pinch.active = true; s.pinch.engaged = true; s.pinch.since = frame.timestamp - 55; }
          if (s.pinch.active) this.beginPen(s, x, y, false);
        } else if ((this.tool === 'energy' || this.tool === 'eraser') && down && !overTool && !linked && (phase === 'engaged' || s.holdUntil > frame.timestamp)) {
          if (phase === 'engaged') s.holdUntil = frame.timestamp + 120;
          if (this.tool === 'energy') this.beginPen(s, x, y, true);
          else { s.source = 'eraser'; s.started = true; s.extent = 0; this.eraseting = true; this.eraseAt(x, y); s.effect = '划选并抬起 · 松手提交擦除'; s.color = '#ffbea2'; s.state = 'engaged'; }
        } else if (s.pinch.active && phase === 'cancelled') { s.effect = '按下太短 · 尚未落笔'; s.state = 'ready'; s.color = '#ffc682'; }
        if (s.started) this.paintControls(true);
      } else if (s.source === 'eraser') {
        s.extent += Math.hypot(x - s.previous.x, y - s.previous.y); this.eraseAt(x, y);
      }
      if (overTool && !s.started && this.tool !== 'eraser') {
        if (s.pinch.active && s.pinch.engaged && hand.isPinching) {
          this.useToolAt(x, y, hand.trackingId); s.pinch.engaged = false; s.pinch.cancelled = true; s.effect = '工具栏已确认'; s.state = 'engaged';
        } else if (!s.pinch.active) { s.effect = (overBar?.dataset.tool === 'color') ? '捏合换色' : '捏合确认这个工具'; }
      }
      if (!s.started && !overTool && this.tool === 'eraser' && !hand.isPinching && !linked) { this.eraserX = x; this.eraserY = y; }
      if (this.pairVisibleAt + 1800 > frame.timestamp && openHands.length === 2) s.effect ||= '双掌对齐可绘制能量纹';
      if (s.effect) s.state = hand.isPinching && s.pinch.active && !s.pinch.engaged ? 'ready' : s.state;
      this.placed.set(hand.trackingId, { x: hand.palmCenter.x * this.width, y: hand.palmCenter.y * this.height, radius: Math.max(20, Math.min(47, this.width * .03)), flexibility: Math.max(.33, 1 - (hand.fingerCurls[1] + hand.fingerCurls[2] + hand.fingerCurls[3] + hand.fingerCurls[4]) / 4), color: s.color, state: s.state, gesture: hand.gesture });
    }
    for (const [id, s] of this.active) { if (present.has(id)) continue; if (s.started) { if (s.source === 'pen') this.activatePath(s); s.started = false; s.source = null; } this.active.delete(id); }
    this.placed.clear();
    if (!frame.hands.length) this.duet.reset();
    this.eraseOnRelease(frame);
    if (ds === 'cancelled' && priorDuet === 'engaged' && frame.hands.length !== 2 && this.strokes.length) this.say('共作中断 · 已保留之前一笔，未把丢手当作完成。');
    if (!this.startedAny()) this.eraseting = false;
    const ambient = this.strokes.length && (this.strokes.some(s => s.style === 'ribbon') || linked);
    if (ambient && !this.reduced) { for (const s of this.strokes) for (let i = 0; i < s.points.length; i++) { const p = s.points[i]; if (Math.random() > (linked ? .0075 : .0028)) continue; if (this.ledger.length < (linked ? 220 : 90)) this.ledger.push({ x: p.x + (Math.random() - .5) * s.width * 1.2, y: p.y + (Math.random() - .5) * s.width, vx: (Math.random() - .5) * 11, vy: -7 - Math.random() * 13, color: s.color, width: .7 + (i % 3) * .19, length: 4 + Math.random() * 5 }); } }
    this.updateFx(frame, dt, linked, ds);
    if (ds === 'released' || ds === 'cancelled') this.duet.reset();
  }
  private pairVisibleAt = -Infinity;
  private useToolAt(x: number, y: number, _id: number): void {
    const el = document.elementFromPoint(x, y) as HTMLElement | null, tool = el?.closest<HTMLElement>('.canvas-toolbar button');
    if (!tool) return;
    const id = tool.dataset.color !== undefined ? 'swatch:' + tool.dataset.color : tool.dataset.tool ?? '';
    const entry = id.startsWith('swatch:') ? this.swatchBtns.find(b => b.dataset.color === id.slice(7)) : this.buttons.find(b => b.id === id)?.el;
    if (!entry || entry.disabled) { soundSynth.playDenied(0, 'busy'); return; }
    // Use the physical gesture's activation, not the synthetic click on the same button: it doesn't re-enter here.
    if (id.startsWith('swatch:')) this.selectColor(this.swatchBtns.indexOf(entry));
    else if (id === 'copy') { this.notice = { title: '请先按「完成并落印」', detail: '写完后将当前画作封存再导出，避免只导出到一半。', tone: 'info' }; soundSynth.playDenied(0, 'not-ready'); }
    else { const selected = this.buttons.find(b => b.el === entry); if (selected) this.performTool(selected.id, false); }
  }
  private performTool(id: string, synthetic = true): void {
    // Toolbar actions never call export while an active stroke is still live. Completed work must be stamped first.
    const action: Record<string, () => void> = {
      color: () => this.selectColor(this.colorIndex + 1), style: () => this.cycleStyle(), pen: () => this.setTool('pen'), energy: () => this.setTool('energy'), eraser: () => this.setTool('eraser'),
      size: () => this.cycleSize(), sym: () => this.cycleSymmetry(), undo: () => this.undo(), clear: () => this.confirmClear(), finish: () => this.finish(), copy: () => { if (this.startedAny()) this.finish(); this.exportPng(); }, reset: () => this.confirmClear(),
    };
    if (action[id]) { if (!synthetic && id === 'copy') { this.exportPng(); return; } action[id](); }
  }
  private confirmClear(): void { this.commitAll(); if (this.strokes.length || this.ledger.length) this.saveBlank(); this.clearCanvas(); this.say('已清空当前画作，可按撤销取回。'); }
  public inspectHand(trackingId: number): CanvasLook {
    const s = this.active.get(trackingId);
    return { color: s?.color ?? '#71cfe5', state: s?.state ?? 'idle', action: s?.effect || (this.tool === 'energy' ? '捏合供能 · 张开抬笔' : this.tool === 'eraser' ? '单指划过要擦除的笔迹' : this.guideTarget === trackingId ? '工具区：捏合确认' : '一指缓慢书写 · 张开手掌可抬笔'), context: this.guideTarget === trackingId ? 'tool' : 'canvas' };
  }
  public inspectPalm(trackingId: number): PalmAnchor | undefined { return this.placed.get(trackingId); }
  public onCanvasBackdrop(visible: boolean): void { this.foreground = visible; }
  public describeContext(): string { const c = this.active.get(this.guideTarget); return c?.effect || (this.tool === 'pen' ? '一指书写、捏合供能、张开手掌抬笔。' : this.tool === 'energy' ? '捏合在画布供能，松开完成笔迹。' : '在画作上划选，可擦掉相交的整笔。'); }
  public getNotice() { const n = this.notice; this.notice = null; return n; }
  public resetGesture(): void { for (const h of this.active.values()) { if (h.started) this.commitAny(h); h.started = false; h.source = null; h.pinch = idleHold(); } this.pairVisibleAt = -Infinity; this.duet.reset(); this.eraseting = false; this.ledger = []; soundSynth.cancelAll(); }
  private finishCurrent(s: HandState, _hand: TrackedHand, effect: string): void {
    const source = s.source; s.started = false; s.source = null;
    if (source === 'pen') { this.activatePath(s); return; }
    this.rebuildStable(); this.paintControls(true);
    if (source === 'energy') { const st = this.strokes.find(st => st.id === s.workId); if (st && s.extent > 5) { this.saveBlank(); this.rebuildStable(); this.say('已松开供能 · 流光笔迹保留。'); } }
    if (source === 'eraser') this.eraseting = false;
    s.effect = effect;
  }
  private commitAny(s: HandState): void { if (s.source === 'pen') this.activatePath(s); else { this.rebuildStable(); } s.source = null; }
  private emitSpark(x: number, y: number, color: string): void { const life = .28 + Math.random() * .24; this.sparks.push({ x, y, vx: (Math.random() - .5) * 22, vy: -12 - Math.random() * 19, life, maxLife: life, color, size: .63 + Math.random() * 1.37 }); }
  private eraseAt(x: number, y: number): void {
    let found = 0;
    for (let idx = this.strokes.length - 1; idx >= 0; idx--) {
      const s = this.strokes[idx];
      if (s.points.some(p => Math.hypot(p.x - x, p.y - y) < s.width * .6 + 11)) { this.eraseFlags[idx] = true; found++; for (let i = 0; i < s.points.length; i += Math.max(1, Math.floor(s.points.length / 38))) { const p = s.points[i]; if (this.sparks.length < 190) { const life = .25 + Math.random() * .29; this.sparks.push({ x: p.x, y: p.y, vx: Math.sin(i * 1.73) * 18, vy: -17 - Math.random() * 17, life, maxLife: life, color: s.color, size: .75 + Math.random() * 1.0 }); } } }
    }
    void found;
  }
  private eraseFlags: boolean[] = [];
  private eraseOnRelease(frame: HandFrame): void {
    if (!frame.hands.some(h => this.active.get(h.trackingId)?.source === 'eraser')) {
    if (this.eraseting) {
      const death = this.strokes.map((_, i) => !!this.eraseCandidateFlags[i]);
      const first = death.indexOf(true);
      if (first >= 0) {
        const kept = this.strokes[first];
        const snapshot = this.strokes.map(s => ({ ...s, line: s.line.slice(), ribbon: s.ribbon.slice() }));
        this.history.push({ type: 'erase', index: first, strokes: snapshot }); this.history.splice(12);
        this.strokes = this.strokes.filter((_, i) => !death[i]);
        this.rebuildStable(); this.paintControls(true);
        this.notice = { title: `已擦除 ${death.filter(Boolean).length} 笔`, detail: `撤销可恢复。${this.strokes.length ? '其余笔迹保留。' : '画布已空，可以重画。'}`, tone: 'info' };
        soundSynth.playModeSwitch(0, 'erase');
        void kept;
      }
      this.eraseting = false; this.eraseCandidateFlags = [];
    }
    }
  }
  private startedAny(): boolean { return [...this.active.values()].some(s => s.started); }
  // Overlay calls are merged into `placePalm`; keep explicit canvas coordinates to align with the 3D preview.
  private updateFx(frame: HandFrame, dt: number, linked: boolean, ds: string): void {
    const overlayFx = this.fxCtx;
    if (!overlayFx) return;
    const ctx = overlayFx;
    ctx.clearRect(0, 0, this.width, this.height); const now = frame.timestamp;
    // Clean layer shows committed strokes. This layer contains all drafting work, handle indicators and guides.
    const live = this.strokes.filter(s => [...this.active.values()].some(h => h.started && h.workId === s.id));
    for (const s of live) this.drawStroke(s, ctx, true);
    if (this.tool === 'eraser' && this.finger && !this.startedAny()) {
      ctx.save(); ctx.strokeStyle = `rgba(255,190,163,${this.eraseting ? .87 : .57})`; ctx.lineWidth = 1.3; ctx.setLineDash([3, 5]); ctx.beginPath(); ctx.arc(this.eraserX, this.eraserY, 22, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    }
    if (this.symmetry !== 1 && !linked) {
      ctx.save(); ctx.setLineDash([3, 9]); ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(138,216,237,.15)';
      if (this.symmetry === 2) { ctx.beginPath(); ctx.moveTo(this.width / 2, 75); ctx.lineTo(this.width / 2, this.height - 55); ctx.stroke(); }
      else for (let i = 0; i < 3; i++) { const a = i * Math.PI / 3, r = Math.min(this.width, this.height) * .32; ctx.beginPath(); ctx.moveTo(this.width / 2 - Math.cos(a) * r, this.height / 2 - Math.sin(a) * r); ctx.lineTo(this.width / 2 + Math.cos(a) * r, this.height / 2 + Math.sin(a) * r); ctx.stroke(); }
      ctx.restore();
    }
    if (now - this.lastVictory < 1500 && !this.reduced) {
      ctx.save(); ctx.fillStyle = '#a7d6df'; ctx.font = '600 11px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.textAlign = 'center'; ctx.globalAlpha = clamp((1650 - (now - this.lastVictory)) / 550, 0, 1);
      ctx.fillText(`PALETTE   /   ${BRUSH_COLORS[this.colorIndex].label}`, this.width / 2, this.height - 38); ctx.restore();
    }
    if (ds === 'ready' || linked) {
      const p = this.duet.current, a = { x: p.a.x * this.width, y: p.a.y * this.height }, b = { x: p.b.x * this.width, y: p.b.y * this.height }, mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      ctx.save(); ctx.lineWidth = linked ? 1.5 : 1; ctx.strokeStyle = linked ? 'rgba(158,254,224,.73)' : 'rgba(165,225,232,.42)'; ctx.setLineDash(linked ? [5, 11] : [3, 8]); ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(5,16,27,.83)'; ctx.strokeStyle = 'rgba(144,234,214,.29)'; ctx.beginPath(); ctx.roundRect(mid.x - 82, mid.y - 31, 164, 22, 4); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#c8ffec'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = '600 10px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.fillText(linked ? `STELLAR INK × ${p.progress.toFixed(2)}` : '对齐双掌 · 保持后进入能量共作', mid.x, mid.y - 20); ctx.restore();
      if (linked && this.strokes.length) this.drawStarWeave(ctx, linked, now);
    }
    if (this.tool === 'eraser' && this.eraseting) {
      const h = [...this.active.values()].find(s => s.source === 'eraser');
      const flags = this.strokes.map(s => s.points.some(p => Math.hypot(p.x - (h?.x ?? this.eraserX), p.y - (h?.y ?? this.eraserY)) < s.width * .6 + 11));
      ctx.save(); ctx.setLineDash([3, 4]); ctx.strokeStyle = 'rgba(255,185,155,.73)'; ctx.lineWidth = 1.1; this.strokes.forEach((s, i) => { if (flags[i]) { const first = s.points[0], last = s.points[s.points.length - 1]; if (first && last) { ctx.beginPath(); ctx.moveTo(first.x, first.y); ctx.lineTo(last.x, last.y); ctx.stroke(); } } }); ctx.restore();
      this.eraseCandidateFlags = flags;
    } else this.eraseCandidateFlags = [];
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const sp = this.sparks[i]; sp.life -= dt; if (sp.life <= 0) { this.sparks.splice(i, 1); continue; }
      sp.x += sp.vx * dt; sp.y += sp.vy * dt; sp.vx *= Math.pow(.22, dt); sp.vy *= Math.pow(.22, dt);
      ctx.save(); ctx.globalAlpha = Math.min(1, sp.life / sp.maxLife * 1.42); ctx.fillStyle = sp.color; ctx.beginPath(); ctx.arc(sp.x, sp.y, sp.size, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    }
    for (let i = this.ledger.length - 1; i >= 0; i--) {
      const sp = this.ledger[i]; sp.x += sp.vx * dt; sp.y += sp.vy * dt; sp.vx *= Math.pow(.39, dt); sp.vy *= Math.pow(.34, dt);
      if (sp.x < -18 || sp.x > this.width + 18 || sp.y < -18 || sp.y > this.height + 18) { this.ledger.splice(i, 1); continue; }
      ctx.save(); ctx.globalAlpha = linked ? .51 : .30; ctx.strokeStyle = sp.color; ctx.lineWidth = sp.width; ctx.beginPath(); ctx.moveTo(sp.x, sp.y); ctx.lineTo(sp.x + sp.vx * dt * sp.length, sp.y + sp.vy * dt * sp.length); ctx.stroke(); ctx.restore();
    }
    for (const hand of frame.hands) {
      const cast = this.active.get(hand.trackingId); const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height;
      ctx.save(); ctx.globalAlpha = .79; ctx.strokeStyle = cast?.color ?? '#6dd6e8';
      if (cast?.started || cast?.state === 'engaged') {
        if (!linked || hand.gesture !== 'OPEN_PALM') {
          ctx.lineWidth = 1.15; ctx.beginPath(); ctx.arc(x, y, this.tool === 'eraser' ? 17 : this.brushSize + 11, 0, Math.PI * 2); ctx.stroke();
          if (this.tool === 'pen' && hand.gesture === 'POINT' && this.startedAny()) { ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.arc(x, y, this.brushSize + 15.5, 0, Math.PI * 2); ctx.stroke(); }
        }
        this.drawCanvasTipLabel(ctx, cast.effect, x, y, cast.color);
      } else if (this.tool === 'pen' && hand.gesture === 'POINT' && !this.guideTarget) { ctx.lineWidth = 1; ctx.globalAlpha = .43; ctx.beginPath(); ctx.arc(x, y, this.brushSize + 12, 0, Math.PI * 2); ctx.stroke(); }
      if (hand.isPinching && cast?.pinch.active && !cast.pinch.engaged) { ctx.lineWidth = 1.4; ctx.strokeStyle = '#ffc98a'; ctx.globalAlpha = .86; ctx.beginPath(); ctx.arc(x, y, 25, 0, Math.PI * 2); ctx.stroke(); }
      ctx.restore();
    }
    // Draw palms before collecting labels, so the guiding particle shape is the primary identity.
    for (const hand of frame.hands) {
      const cast = this.active.get(hand.trackingId); const palm = this.placed.get(hand.trackingId); if (!palm || !cast) continue;
      renderPalm(ctx, { ...palm, color: /^\d+$/.test(palm.color) ? this.chooseColor() : palm.color }, now, this.reduced, this.foreground);
      if ((cast.started || (linked && hand.gesture === 'OPEN_PALM')) && cast.effect) {
        const text = cast.effect, tw = Math.min(270, ctx.measureText(text).width + 22), lx = clamp(cast.x - tw / 2, 8, this.width - tw - 8), ly = clamp(cast.y + 32, 104, this.height - 82);
        ctx.save(); ctx.fillStyle = 'rgba(6,15,25,.87)'; ctx.strokeStyle = `${palm.color}88`; ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(lx, ly, tw, 22, 4); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#d5fff1'; ctx.font = '500 10px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'center'; ctx.fillText(text, lx + tw / 2, ly + 11.5, tw - 8); ctx.restore();
      }
    }
    const top = [...(this.root?.querySelectorAll<HTMLElement>('.canvas-toolbar,.studio-head,.studio-panel') ?? [])].reduce((s, e) => s + e.getBoundingClientRect().height, 0);
    const hint = this.tool === 'pen' ? '一指慢写；捏合改供能；张掌抬笔。' : this.tool === 'energy' ? '捏合供能落笔；张开结束笔迹。' : '划过相交笔迹，松手提交擦除。';
    if (this.tipsEl) this.tipsEl.textContent = top < this.height - 150 ? hint : '';
    if (this.labelEl && !this.labelEl.textContent) this.labelEl.textContent = hint;
  }
  private eraseCandidateFlags: boolean[] = [];
  private drawCanvasTipLabel(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
    if (!text) return;
    ctx.save(); ctx.font = '500 10px "Space Grotesk", "Microsoft YaHei", sans-serif'; const w = Math.min(196, ctx.measureText(text).width + 16), lx = clamp(x - w / 2, 7, this.width - w - 7), ly = clamp(y + 28, 101, this.height - 72);
    ctx.fillStyle = 'rgba(5,14,24,.87)'; ctx.strokeStyle = colorAlpha(color, .56); ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(lx, ly, w, 22, 4); ctx.fill(); ctx.stroke(); ctx.fillStyle = '#e1fff5'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(text, lx + w / 2, ly + 11.5, w - 6); ctx.restore();
  }
  private drawStarWeave(ctx: CanvasRenderingContext2D, _linked: boolean, now: number): void {
    // A linked relay traces actual committed contours. It doesn't replay or erase them on release.
    const p = this.duet.current, a = { x: this.width * .5 + (p.a.x - .5) * this.width * 1.1, y: this.height * .5 + (p.a.y - .5) * this.height * 1.65 }, b = { x: this.width * .5 + (p.b.x - .5) * this.width * 1.1, y: this.height * .5 + (p.b.y - .5) * this.height * 1.65 };
    ctx.save(); ctx.lineWidth = 1.03; ctx.strokeStyle = '#a5fbe4';
    for (let i = 0; i < this.strokes.length; i++) {
      const s = this.strokes[i]; if (s.points.length < 2) continue;
      ctx.beginPath(); const n = Math.max(4, Math.min(56, Math.floor(s.points.length / 2)));
      const fx = (j: number) => { const k = j / n, q = s.points[clamp(Math.floor(k * (s.points.length - 1)), 0, s.points.length - 1)]; return { x: (1 - k) * a.x + k * b.x + (q.x - this.width * .5) * .57 + Math.sin(k * Math.PI * 3 + i + now * .00072) * (9 + p.progress * 4), y: (1 - k) * a.y + k * b.y + (q.y - this.height * .5) * .57 + Math.sin(k * Math.PI * 2 + i + now * .0011) * 9 }; };
      for (let j = 0; j <= n; j++) { const pt = fx(j); if (j === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y); }
      ctx.globalAlpha = .41 + .42 * Math.sin(i * 1.4 + p.progress * 2.0) * .5; ctx.stroke();
      for (let j = 3; j < n; j += Math.max(3, Math.round(7 / Math.max(.5, p.progress)))) { const q = fx(j); ctx.fillStyle = '#c8ffec'; ctx.globalAlpha = .68; ctx.beginPath(); ctx.arc(q.x, q.y, .95 + (j % 3) * .29, 0, 2 * Math.PI); ctx.fill(); }
    }
    ctx.restore();
  }
  public resize(width: number, height: number): void {
    this.width = Math.max(1, width); this.height = Math.max(1, height);
    // Reset the hover owner on resize: cached toolbar bounds must never leak into paint input.
    this.guideTarget = 0;
    this.measureAndPaint(); this.paintControls(true);
  }
  public unmount(): void { this.resetGesture(); this.root?.remove(); this.root = null; this.canvas = this.ctx = null; this.fxCanvas = this.fxCtx = null; this.buttons = []; this.swatchBtns = []; this.labelEl = null; this.clock = null; }
  // The guide is intentionally task-led. Shortcut keys stay in the canvas toolbar, avoiding 10-line wall text.
  public getGuide(): GestureGuideItem[] { return [
    { gesture: '一指落笔', action: '在画布书写，张开手掌或翻离收笔；捏合不写字' },
    { gesture: '捏合供能', action: '供能笔落笔；松开或张开结束流光' },
    { gesture: '单指擦除', action: '选橡皮后划过笔迹，松手提交，可撤销' },
    { gesture: '双掌共作', action: '画过一次后双掌相对、保持后开合，星图叠在成果上' },
    { gesture: '完成并落印', action: '笔迹封存，保留原稿；导出只含画作视觉' },
  ]; }
  public getTelemetry(): TelemetryItem[] { return [
    { label: '当前笔触', value: `${BRUSH_COLORS[this.colorIndex].label} · ${this.brushStyle === 'ink' ? '光墨' : this.brushStyle === 'bead' ? '粒子' : '丝带'}` },
    { label: '笔迹操作', value: `${this.strokes.length} 笔 / 已落 ${this.works} 印` },
    { label: '落笔状态', value: this.startedAny() ? '正在进行' : this.strokes.length ? '成果已可见' : '等待落墨' },
    { label: '对称', value: this.symmetry === 1 ? '不复制' : this.symmetry === 2 ? '新笔镜像' : '新笔六重' },
  ]; }
}

function colorAlpha(hex: string, alpha: number): string { const n = Number.parseInt(hex.replace('#', ''), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${alpha})`; }

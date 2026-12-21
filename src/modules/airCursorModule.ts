import { DuetControl } from '../core/duetControl';
import { advanceHold, idleHold, type HoldPhase, type HoldState } from '../core/gestureActions';
import { clamp } from '../core/handGeometry';
import type { PalmAnchor } from '../core/palmField';
import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, TelemetryItem, TrackedHand } from '../types/hand';

export type AirMode = 'fixed' | 'adjust' | 'pan';
export interface AirLook {
  color: string;
  state: PalmAnchor['state'];
  action: string;
  context?: 'slider' | 'pad' | 'grab' | 'blank';
}
interface Slider {
  id: 'energy' | 'freq' | 'shield'; label: string; unit: string; value: number;
  row: HTMLElement; track: HTMLElement; fill: HTMLElement; val: HTMLElement; handle: HTMLElement; ghost: HTMLElement;
}
interface Pad { id: 'overdrive' | 'gravlock' | 'sonar' | 'reset'; label: string; el: HTMLButtonElement; active: boolean }
interface Card { id: 'reactor' | 'scope' | 'matrix' | 'logs'; el: HTMLElement; x: number; y: number; vx: number; vy: number; homeX: number; homeY: number; width: number; height: number }
type Grab = { kind: 'slider'; id: Slider['id'] } | { kind: 'card'; id: Card['id']; x: number; y: number };
interface HandControl {
  pinch: HoldState; grab: Grab | null;
  primary: 'sliders' | 'pads' | 'cards' | 'stage'; targetId: string;
  downX: number; downY: number; effect: string; char: 'idle' | 'active' | 'ready'; latest: TrackedHand | null; seenAt: number; edge: 'PINCH' | 'PRESS' | 'HOLD' | '';
}
interface Ripple { x: number; y: number; r: number; to: number; alpha: number; color: string }
interface PendingSlider { kind: 'slider'; id: Slider['id']; value: number; seen: number }
interface PendingCard { kind: 'card'; id: Card['id']; x: number; y: number; seen: number }

const SLIDERS: Array<{ id: Slider['id']; label: string; unit: string; initial: number }> = [
  { id: 'energy', label: '输出功率', unit: 'TW', initial: 0 },
  { id: 'freq', label: '谐振频率', unit: 'Hz', initial: 0.44 },
  { id: 'shield', label: '约束稳定', unit: '%', initial: 0.72 },
];
const BOUNDS: Record<Slider['id'], [number, number]> = { energy: [0.22, 0.92], freq: [0.20, 0.86], shield: [0.28, 0.96] };
const clampSlider = (id: Slider['id'], v: number) => clamp(v, BOUNDS[id][0], BOUNDS[id][1]);
const TITLES: Record<Card['id'], string> = { reactor: '动力核心', scope: '信号示波', matrix: '模式矩阵', logs: '运行记录' };

export class AirCursorModule implements ExperimentModule {
  public readonly id = 'air-ui';
  public readonly code = 'MOD-01';
  public readonly title = '隔空操控台';
  public readonly subtitle = 'SPATIAL CONTROL';
  private root: HTMLElement | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;
  private waveA: SVGPathElement | null = null;
  private waveB: SVGPathElement | null = null;
  private logBox: HTMLElement | null = null;
  private powerEl: HTMLElement | null = null;
  private statusEl: HTMLElement | null = null;
  private objectiveEl: HTMLElement | null = null;
  private cursorEls: HTMLElement[] = [];
  private width = 1280;
  private height = 720;
  private cards: Card[] = [];
  private sliders: Slider[] = [];
  private pads: Pad[] = [];
  private controls = new Map<number, HandControl>();
  private placed = new Map<number, PalmAnchor>();
  private ripples: Ripple[] = [];
  private logs: string[] = [];
  private phase = 0;
  private power = 0;
  private heat = 0.12;
  private overdrive = false;
  private gravLock = false;
  private sonarAt = -Infinity;
  private interactionCount = 0;
  private pending: PendingSlider | PendingCard | null = null;
  private notice: { title: string; detail: string; tone?: 'info' | 'success' | 'warn' } | null = null;
  private reduced = false;
  private heldEnergy: number | null = null;
  private duet = new DuetControl({ minSpan: 0.24, maxSpan: 0.73, relative: true, allow: (a, b) => Math.abs(a[0].y - b[0].y) < 0.30 });
  private frameNow = 0;
  // No gesture-owned audio when nobody interacts: the audio context starts lazily.

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth;
    this.height = container.clientHeight || window.innerHeight;
    this.cards = []; this.sliders = []; this.pads = []; this.ripples = []; this.logs = []; this.controls.clear(); this.effectsClear();
    this.interactionCount = 0; this.power = 0; this.heat = 0.12; this.heldEnergy = null; this.pending = null; this.overdrive = false; this.gravLock = false; this.sonarAt = -Infinity;
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const root = document.createElement('div'); this.root = root; root.className = 'air-stage';
    root.innerHTML = `
      <canvas class="air-fx-canvas" aria-hidden="true"></canvas>
      <section class="air-brief" data-hud-control="true">
        <span class="eyebrow">MODULE 01 / POWER LINK</span>
        <h1>给反应堆接通能量</h1>
        <p class="air-objective" aria-live="polite"></p>
        <div class="air-power-track" aria-label="输出功率"><div class="air-power-fill"></div><span class="air-power-spark"></span></div>
        <div class="air-metrics"><span>输出 <b class="air-power-val">0.0 TW</b></span><span>热负荷 <b class="air-heat-val">12%</b></span><span>反应堆 <b class="air-status-val">待机</b></span></div>
      </section>`;
    const fxCanvas = root.querySelector<HTMLCanvasElement>('.air-fx-canvas')!;
    this.fxCanvas = fxCanvas; this.fxCtx = fxCanvas.getContext('2d');
    this.powerEl = root.querySelector('.air-power-fill'); this.objectiveEl = root.querySelector('.air-objective'); this.statusEl = root.querySelector('.air-status-val');

    const reactor = this.createCard('reactor', 'CORE // POWER', '单指捏合 · 上下调节');
    const sliderWrap = document.createElement('div'); sliderWrap.className = 'air-slider-group'; reactor.el.appendChild(sliderWrap);
    SLIDERS.forEach(def => {
      const row = document.createElement('div'); row.className = 'air-slider-row';
      row.innerHTML = `<div class="air-slider-meta"><span>${def.label}</span><span>${def.unit}</span></div><div class="air-slider-track" role="slider" tabindex="0" aria-label="${def.label}" aria-valuemin="${BOUNDS[def.id][0]}" aria-valuemax="${BOUNDS[def.id][1]}" aria-orientation="vertical"><div class="air-slider-fill"></div><span class="air-slider-ghost"></span><span class="air-slider-handle"></span></div><div class="slider-hint">${def.id === 'energy' ? '捏合后上下拖动' : '按住 · 延续设定'}</div>`;
      const track = row.querySelector<HTMLElement>('.air-slider-track')!, fill = row.querySelector<HTMLElement>('.air-slider-fill')!, handle = row.querySelector<HTMLElement>('.air-slider-handle')!, ghost = row.querySelector<HTMLElement>('.air-slider-ghost')!, val = row.querySelector<HTMLElement>('.air-slider-meta span:last-child')!;
      const slider: Slider = { ...def, value: def.initial, row, track, fill, val, handle, ghost };
      this.paintSlider(slider); sliderWrap.appendChild(row); this.sliders.push(slider);
      track.addEventListener('keydown', e => {
        if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown' && e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        e.preventDefault();
        const step = (e.key === 'ArrowUp' || e.key === 'ArrowRight' ? 1 : -1) * 0.05;
        if (slider.id === 'energy') this.changePower(clampSlider(slider.id, this.power + step));
        else { slider.value = clampSlider(slider.id, slider.value + step); this.paintSlider(slider); }
        this.syncPower();
      });
    });
    const scope = this.createCard('scope', 'LIVE // LOAD', '输入改变 · 输出可感');
    scope.el.insertAdjacentHTML('beforeend', `<svg class="air-wave-svg" viewBox="0 0 240 92" preserveAspectRatio="none" aria-label="实时功率与热负荷波形"><path class="wave-ghost" d="M0 46H240"/><path class="wave-b" fill="none" stroke="rgba(0,255,157,.45)" stroke-width="1.4"/><path class="wave-a" fill="none" stroke="#00f0ff" stroke-width="2"/></svg><div class="wave-legend"><span>— 实时输出</span><span>— 热负荷</span></div>`);
    this.waveA = scope.el.querySelector('.wave-a'); this.waveB = scope.el.querySelector('.wave-b');
    const matrix = this.createCard('matrix', 'SYSTEM // MODES', '按住片刻 · 一次确认');
    const grid = document.createElement('div'); grid.className = 'air-toggle-grid';
    ([['overdrive', '超频 · 加速输出'], ['gravlock', '锁定 · 禁止拖拽'], ['sonar', '扫描 · 标出对象'], ['reset', '复位 · 归位卡片']] as const).forEach(([id, label]) => {
      const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'air-pad'; btn.textContent = label;
      btn.addEventListener('click', () => this.triggerPad(id, this.width * 0.38, this.height * 0.58));
      grid.appendChild(btn); this.pads.push({ id, label, el: btn, active: false });
    });
    matrix.el.appendChild(grid);
    const logCard = this.createCard('logs', 'EVENT // TRACE', '状态 · 保持可见');
    const logBox = document.createElement('div'); logBox.className = 'air-log-box'; logBox.setAttribute('aria-live', 'polite'); logCard.el.appendChild(logBox); this.logBox = logBox;
    this.cursorEls = [0, 1].map(() => { const el = document.createElement('div'); el.className = 'air-cursor-el'; el.setAttribute('aria-hidden', 'true'); root.appendChild(el); return el; });
    container.appendChild(root);
    this.measureCards();
    this.centerCards();
    this.pushLog('就绪 · 输出待机。先捏合功率通道，再试试双掌协同。');
    this.syncPower();
  }
  private effectsClear(): void { this.placed.clear(); }
  private createCard(id: Card['id'], title: string, sub: string): Card {
    const el = document.createElement('section'); el.className = 'air-card'; el.dataset.card = id; el.tabIndex = 0; el.setAttribute('aria-label', `${TITLES[id]}，可拖拽`);
    el.innerHTML = `<div class="air-card-header"><div><span class="eyebrow">${sub}</span><h2 class="air-card-title">${title}</h2></div><span class="grab-glyph" aria-hidden="true">⠿</span></div>`;
    const card: Card = { id, el, x: 0, y: 0, vx: 0, vy: 0, homeX: 0, homeY: 0, width: 0, height: 0 };
    el.addEventListener('keydown', e => {
      const dir = e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowUp' || e.key === 'ArrowDown';
      if (!dir) return;
      e.preventDefault();
      if (this.gravLock) { this.notice = { title: '卡片已锁定', detail: '先解除「锁定」，再移动卡片。', tone: 'warn' }; soundSynth.playDenied(); return; }
      if (e.key === 'ArrowLeft') card.x -= 22;
      else if (e.key === 'ArrowRight') card.x += 22;
      else if (e.key === 'ArrowUp') card.y -= 22;
      else card.y += 22;
      this.constrainCard(card);
    });
    this.root?.appendChild(el); this.cards.push(card); return card;
  }
  private topSpace(): number { return parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--hud-top-offset')) || 102; }
  private measureCards(): void {
    for (const c of this.cards) { c.el.classList.remove('card-wide'); c.el.style.width = ''; }
    const compact = this.width < 1120;
    const left = Math.max(14, Math.min(313, this.width * 0.24));
    const total = Math.max(380, this.width - left - 22);
    const gap = compact ? 10 : 13;
    const top = Math.max(160, this.topSpace() + 66);
    const full = Math.min(312, (total - gap) / 2);
    const reactor = this.cards.find(c => c.id === 'reactor')!, scope = this.cards.find(c => c.id === 'scope')!, matrix = this.cards.find(c => c.id === 'matrix')!, log = this.cards.find(c => c.id === 'logs')!;
    if (compact) {
      reactor.el.classList.add('card-wide');
      reactor.el.style.width = `${Math.min(290, total)}px`;
      scope.el.style.width = `${Math.min(260, total)}px`;
      matrix.el.style.width = `${Math.min(290, total)}px`;
      log.el.style.width = `${Math.min(260, total)}px`;
      const rHeight = reactor.el.offsetHeight;
      reactor.x = left; reactor.y = top;
      scope.homeX = left + reactor.el.offsetWidth + gap; scope.homeY = top;
      matrix.homeX = left; matrix.homeY = Math.min(this.height - 330, top + rHeight + 13);
      log.homeX = Math.min(this.width - log.el.offsetWidth - 16, matrix.homeX + matrix.el.offsetWidth + gap); log.homeY = matrix.homeY;
    } else {
      // Set explicit widths first: otherwise the initial measured card width is the
      // collapsed intrinsic content width and the whole 4-card grid drifts left.
      reactor.el.style.width = `${full}px`;
      scope.el.style.width = `${full}px`;
      matrix.el.style.width = `${full}px`;
      log.el.style.width = `${full}px`;
      const firstH = Math.max(reactor.el.offsetHeight, scope.el.offsetHeight);
      reactor.homeX = left; reactor.homeY = top;
      scope.homeX = left + full + gap; scope.homeY = top;
      const lowerH = Math.max(matrix.el.offsetHeight, log.el.offsetHeight);
      const bottom = Math.max(top + firstH + gap, Math.min(this.height - lowerH - 58, top + 228));
      matrix.homeX = left; matrix.homeY = bottom;
      log.homeX = left + full + gap; log.homeY = bottom;
    }
    for (const c of this.cards) { c.homeY = c.homeY ?? top; c.x = c.homeX; c.y = c.homeY; c.width = c.el.offsetWidth; c.height = c.el.offsetHeight; c.vx = 0; c.vy = 0; }
  }
  private centerCards(): void { for (const c of this.cards) { c.x = c.homeX; c.y = c.homeY; c.vx = 0; c.vy = 0; c.el.style.transform = `translate3d(${c.x.toFixed(1)}px,${c.y.toFixed(1)}px,0)`; } }
  private constrainCard(c: Card): void { c.x = clamp(c.x, 14, Math.max(14, this.width - c.width - 14)); c.y = clamp(c.y, this.topSpace(), Math.max(this.topSpace(), this.height - c.height - 68)); }
  private paintSlider(s: Slider): void {
    const [min, max] = BOUNDS[s.id]; const p = clamp((s.value - min) / (max - min), 0, 1);
    s.fill.style.height = `${p * 100}%`;
    s.handle.style.bottom = `calc(${p * 100}% - 5px)`;
    const val = s.id === 'energy' ? `${(s.value * 9.8).toFixed(1)} TW` : s.id === 'freq' ? `${Math.round(220 + s.value * 1600)} Hz` : `${Math.round(s.value * 100)}%`;
    // Keep the physical unit visible beside the label, while the measured number replaces the placeholder.
    s.val.textContent = s.id === 'energy' ? `${(s.value * 9.8).toFixed(1)} ${s.unit}` : s.id === 'freq' ? `${Math.round(220 + s.value * 1600)} ${s.unit}` : `${Math.round(s.value * 100)}${s.unit}`;
    s.track.setAttribute('aria-valuenow', s.value.toFixed(2)); s.track.setAttribute('aria-valuetext', val);
  }
  private pushLog(msg: string): void {
    const now = new Date(); const t = `${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
    this.logs.unshift(`${t} ${msg}`); this.logs.splice(6);
    if (this.logBox) this.logBox.replaceChildren(...this.logs.map((item, i) => { const e = document.createElement('div'); e.className = i === 0 ? 'air-log-entry latest' : 'air-log-entry'; e.textContent = item; return e; }));
  }
  private ripple(x: number, y: number, color: string, to = 80): void { this.ripples.push({ x, y, r: 5, to, alpha: 0.50, color }); if (this.ripples.length > 24) this.ripples.shift(); }
  private changePower(next: number): void {
    const v = clamp(next, 0, 0.92);
    if (Math.abs(v - this.power) < 0.0001) return;
    this.power = v;
    this.updateHeat(0);
    this.refreshEnergy();
  }
  private refreshEnergy(): void { const e = this.sliders.find(s => s.id === 'energy'); if (e) { e.value = this.power; this.paintSlider(e); } }
  private updateHeat(dt: number): void {
    const cooling = this.duet.current.state === 'engaged' && this.duet.current.progress >= 1.06;
    const target = clamp(0.08 + Math.pow(this.power / 0.92, 1.8) * (cooling ? 0.53 : 0.69) + (this.overdrive ? 0.17 : 0) - (cooling ? 0.047 : 0), 0.04, 0.99);
    this.heat += (target - this.heat) * (dt ? 1 - Math.exp(-dt * (this.overdrive ? 1.12 : 0.62)) : 0);
    const frequency = this.sliders.find(s => s.id === 'freq'); const shield = this.sliders.find(s => s.id === 'shield');
    if (shield) { shield.value = clampSlider('shield', this.heat > 0.79 ? 0.88 - (this.heat - 0.70) * 1.65 : 0.72 - this.heat * 0.14); this.paintSlider(shield); }
    if (frequency && this.heat > 0.79) { frequency.value = clampSlider('freq', frequency.value - dt * 0.045); this.paintSlider(frequency); }
  }
  private syncPower(): void {
    const root = this.root; if (!root) return;
    const hot = this.heat > 0.79, stable = this.power >= 0.56 && this.power <= 0.79 && this.heat < 0.77;
    root.style.setProperty('--power', this.power.toFixed(3)); root.style.setProperty('--heat', clamp(this.heat, 0, 1).toFixed(3));
    root.classList.toggle('overdrive', this.overdrive); root.classList.toggle('high-heat', hot); root.classList.toggle('power-steady', stable);
    if (this.powerEl) this.powerEl.style.height = `${clamp(this.power / 0.92, 0, 1) * 100}%`;
    const val = root.querySelector('.air-power-val'), hv = root.querySelector('.air-heat-val'); if (val) val.textContent = `${(this.power * 9.8).toFixed(1)} TW`; if (hv) hv.textContent = `${Math.round(this.heat * 100)}%`;
    if (this.statusEl) this.statusEl.textContent = hot ? '热节流' : this.overdrive ? '超频' : this.duet.current.state === 'engaged' ? '协同供能' : this.power >= 0.50 ? '稳定输出' : this.power > 0 ? '低负载' : '待机';
    if (this.objectiveEl) this.objectiveEl.textContent = this.power === 0 && !this.heldEnergy ? '一步接通：捏合第一根滑轨，向上推。' : hot && this.power > 0.65 ? '热节流：降低功率；双掌开合可加快散热。' : this.power > 0.79 ? '输出充足，已高于稳定窗口；小幅回调试试。' : stable && this.duet.current.state !== 'engaged' ? '供能稳定。双掌保持对齐再开合，调节供能与散热。' : this.duet.current.state === 'ready' ? '双掌已对齐；保持片刻建立通路。' : this.duet.current.state === 'engaged' ? (this.duet.current.progress > 1.06 ? '通路展开：冷却增强，热能回落。' : '收拢通道：输出下降，热增更缓和。') : '单手上推输出；隔着一点距离，双掌相对可协同。';
    for (const c of this.cards) {
      const grabbed = [...this.controls.values()].some(o => o.grab?.kind === 'card' && o.grab.id === c.id);
      c.el.classList.toggle('grabbed', grabbed); c.el.classList.toggle('locked-card', this.gravLock);
      c.el.classList.toggle('sonar-reveal', this.frameNow - this.sonarAt < 2300); c.el.classList.toggle('hot-card', hot); c.el.classList.toggle('cool-card', stable);
    }
  }
  private triggerPad(id: Pad['id'], x: number, y: number): void {
    const pad = this.pads.find(p => p.id === id); if (!pad) return;
    const pan = x / this.width * 2 - 1;
    if (id === 'reset') {
      // Cancel unfinished edits instead of silently committing transient values through another command.
      if (this.pending) this.cancelPending();
      this.centerCards(); this.interactionCount++; this.pushLog('复位：卡片归位 · 保留功率与模式'); soundSynth.playModeSwitch(pan, 'reset');
    } else if (id === 'gravlock') {
      this.gravLock = !this.gravLock; pad.active = this.gravLock; pad.el.classList.toggle('on', pad.active); pad.el.setAttribute('aria-pressed', String(pad.active));
      if (this.gravLock) for (const c of this.controls.values()) if (c.grab?.kind === 'card') { const b = this.cards.find(card => card.id === (c.grab as { id: Card['id'] }).id); if (b) { b.vx = 0; b.vy = 0; } if (this.pending?.kind === 'card') this.pending = null; c.grab = null; }
      this.interactionCount++; this.pushLog(this.gravLock ? '已锁定 · 卡片不可拖动；控件仍可调' : '已解锁 · 可重新抓取卡片');
      soundSynth.playModeSwitch(pan, 'lock-toggle');
    } else if (id === 'sonar') {
      this.sonarAt = this.frameNow; this.interactionCount++; this.pushLog('扫描：边界标记保留一段可见时间'); soundSynth.playPulse(pan, 'sonar');
    } else {
      this.overdrive = !this.overdrive; pad.active = this.overdrive; pad.el.classList.toggle('on', pad.active); pad.el.setAttribute('aria-pressed', String(pad.active));
      this.interactionCount++; this.pushLog(this.overdrive ? '超频 · 提频、加速耗电与积热' : '退出超频 · 回到常态负载');
      soundSynth.playPulse(pan, 'overdrive');
    }
    this.ripple(x, y, id === 'overdrive' ? '#ffb866' : id === 'sonar' ? '#76b9ff' : '#8cf5c9', 54);
    this.syncPower();
  }
  private touch(hand: TrackedHand): HandControl {
    let c = this.controls.get(hand.trackingId);
    if (!c) { c = { pinch: idleHold(), grab: null, primary: 'stage', targetId: '', downX: 0, downY: 0, effect: '', char: 'idle', latest: null, seenAt: 0, edge: '' }; this.controls.set(hand.trackingId, c); }
    c.latest = hand; c.seenAt = this.frameNow;
    return c;
  }
  private hit(hand: TrackedHand): { primary: HandControl['primary']; id: string } {
    const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height;
    const hit = (el: Element, pad = 0) => { const r = el.getBoundingClientRect(); return x >= r.left - pad && x <= r.right + pad && y >= r.top - pad && y <= r.bottom + pad; };
    const s = this.sliders.find(s => hit(s.track, 7)); if (s) return { primary: 'sliders', id: s.id };
    const p = this.pads.find(p => hit(p.el)); if (p) return { primary: 'pads', id: p.id };
    const card = this.cards.find(c => hit(c.el)); if (card) return { primary: 'cards', id: card.id };
    return { primary: 'stage', id: '' };
  }
  private cancelPending(): void {
    const p = this.pending; if (!p) return; this.pending = null;
    if (p.kind === 'slider') {
      const s = this.sliders.find(s => s.id === p.id); if (!s) return;
      if (s.id === 'energy') this.changePower(p.value); else { s.value = p.value; this.paintSlider(s); }
    } else { const card = this.cards.find(c => c.id === p.id); if (card) { card.x = p.x; card.y = p.y; card.vx = 0; card.vy = 0; } }
    this.syncPower();
  }
  private finishGrab(c: HandControl, hand: TrackedHand): void {
    const g = c.grab; if (!g) return;
    if (g.kind === 'slider') this.commitSlider(g.id, hand);
    else {
      c.grab = null; const card = this.cards.find(c => c.id === g.id); const p = this.pending;
      if (card) { card.vx = clamp((hand.cursor.x * this.width - g.x) * 8, -420, 420); card.vy = clamp((hand.cursor.y * this.height - g.y) * 8, -420, 420); }
      const moved = p?.kind === 'card' && (p.x !== g.x || p.y !== g.y);
      this.pending = this.pending?.kind === 'card' ? null : this.pending;
      this.pushLog(`${TITLES[g.id]}${moved ? '已移动，松开保留新位置' : '原位放下'}`); soundSynth.playPinchRelease(hand.cursor.x * 2 - 1, 'drop');
    }
    this.syncPower();
  }
  private commitSlider(id: Slider['id'], hand: TrackedHand): void {
    const s = this.sliders.find(s => s.id === id); if (!s) return;
    const p = this.pending;
    this.pending = null;
    if (p?.kind !== 'slider' || p.value === s.value || Math.hypot(hand.cursor.x * this.width - this.controls.get(hand.trackingId)!.downX, hand.cursor.y * this.height - this.controls.get(hand.trackingId)!.downY) < 16) {
      if (p?.kind === 'slider') { s.value = p.value; if (s.id === 'energy') this.changePower(p.value); else this.paintSlider(s); }
      this.notice = { title: '数值未改变', detail: '捏合后拖动，松手才提交。', tone: 'warn' }; soundSynth.playDenied(hand.cursor.x * 2 - 1, 'short-slider');
      return;
    }
    this.interactionCount++;
    this.notice = { title: `${s.label} · ${s.val.textContent}`, detail: s.id === 'energy' ? `输出已保存，热负荷 ${Math.round(this.heat * 100)}%` : '沿竖直方向拖动，松手保存。', tone: 'success' };
    if (id === 'energy') this.pushLog(`输出确认 · ${(this.power * 9.8).toFixed(1)} TW / 热量 ${Math.round(this.heat * 100)}%`); else this.pushLog(`${s.label}确认 · ${s.val.textContent}`);
    soundSynth.playPinchRelease(hand.cursor.x * 2 - 1, 'commit-slider');
    this.syncPower();
  }
  private updateGrab(c: HandControl, hand: TrackedHand, phase: HoldPhase): void {
    const g = c.grab; if (!g) return;
    const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height; const dist = Math.hypot(x - c.downX, y - c.downY);
    if (phase === 'released') { this.finishGrab(c, hand); return; }
    if (phase === 'cancelled') {
      this.cancelPending(); c.grab = null; c.effect = '已撤回 · 原位保留'; soundSynth.playDenied(x / this.width * 2 - 1, 'cancel-grab'); this.syncPower(); return;
    }
    if (phase === 'engaged') {
      c.effect = g.kind === 'card' ? (this.gravLock ? '卡片已锁定 · 松手退出' : '拖动卡片 · 松手保留位置') : '拖动调节 · 松开保存';
      if (g.kind === 'slider') {
        const s = this.sliders.find(s => s.id === g.id); if (!s) return;
        const r = s.track.getBoundingClientRect(); const [min, max] = BOUNDS[s.id]; const v = clamp(min + (max - min) * (1 - (y - r.top) / r.height), min, max);
        if (dist >= 18) {
          if (g.id === 'energy') this.changePower(v); else if (!(this.heat > 0.79 && g.id === 'freq')) { s.value = v; this.paintSlider(s); }
        }
      } else {
        const card = this.cards.find(c => c.id === g.id);
        if (card && !this.gravLock) {
          card.x += x - g.x; card.y += y - g.y; this.constrainCard(card); g.x = x; g.y = y;
          if (this.pending?.kind === 'card' && this.pending.id === card.id) { this.pending.x = card.x; this.pending.y = card.y; }
        }
      }
    } else if (phase === 'hold') c.effect = g.kind === 'card' ? '拖动中 · 松手保留位置' : '调节中 · 松手提交';
  }
  public update(frame: HandFrame): void {
    if (!this.root || !this.fxCtx) return;
    const dt = Math.min(0.05, frame.dt); this.frameNow = frame.timestamp;
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const present = new Set<number>();
    for (const hand of frame.hands) present.add(this.touch(hand).seenAt);
    // A held grab survives a brief dropout, then cancels or commits using its last visible position.
    for (const [id, c] of this.controls) {
      if (c.seenAt === frame.timestamp) continue;
      const offline = frame.timestamp - c.seenAt;
      if (c.grab && offline > 150) { if (c.grab.kind === 'slider') { this.cancelPending(); c.grab = null; c.effect = '追踪中断 · 未保存'; } else if (c.latest) { c.latest = { ...c.latest, cursor: { x: c.latest.cursor.x - c.latest.velocity.x * offline / 1000, y: c.latest.cursor.y - c.latest.velocity.y * offline / 1000 } }; this.finishGrab(c, c.latest); } }
      c.pinch.active = false; c.pinch.engaged = false; c.pinch.cancelled = false;
      if (offline > 320 || !c.latest) {
        if (c.grab && c.latest) this.cancelPending();
        c.grab = null; this.controls.delete(id);
      }
    }
    this.placed.clear();
    // Duet preparation/continuation is resolved before single-hand confirmation so both actions cannot fire together.
    const palms = frame.hands.filter(h => h.gesture === 'OPEN_PALM' && !this.controls.get(h.trackingId)?.grab);
    const oneBlocking = [...this.controls.values()].some(c => c.seenAt === frame.timestamp && (c.grab || c.latest?.gesture === 'FIST' || c.pinch.active));
    let a: TrackedHand | null = null, b: TrackedHand | null = null;
    if (palms.length === 2 && frame.hands.length === 2) {
      [a, b] = palms[0].cursor.x < palms[1].cursor.x ? [palms[0], palms[1]] : [palms[1], palms[0]];
    }
    // A confirmed shared hold owns both palms. A quick pinch before confirmation still yields to the duet.
    const paired = this.duet.current.state === 'engaged' && !oneBlocking;
    const step = this.duet.update(a?.landmarks ?? null, b?.landmarks ?? null, frame.timestamp, oneBlocking);
    const ds = this.duet.current.state;
    if (a && b && step?.state === 'engaged') { soundSynth.stageTone({ x: (a.cursor.x + b.cursor.x) / 2, y: 0.5, radius: 35, flexibility: 1, color: '#00ff9d', state: 'engaged', gesture: 'OPEN_PALM' }, 'lock', 0.8); this.pushLog('双掌对齐 · 供能通路建立，开合调节'); }
    if (step?.state === 'released') { this.pushLog('双手分开 · 保留当前输出'); soundSynth.playPinchRelease(); }
    if (ds === 'engaged') {
      const p = this.duet.current.progress;
      this.heldEnergy = clamp(0.32 + (p - 1) * 0.68, 0.08, 0.91);
      this.changePower(this.heldEnergy); this.updateHeat(dt);
    } else {
      if (this.heldEnergy !== null) {
        if (step?.state === 'cancelled') { this.changePower(this.heldEnergy); this.notice = { title: '协同已中断', detail: '已恢复连接前的输出；双掌对齐后可重试。', tone: 'info' }; }
        else if (step?.state === 'released') {
          this.notice = { title: `协同供能 · ${(this.power * 9.8).toFixed(1)} TW`, detail: `通路保留。当前热负荷 ${Math.round(this.heat * 100)}%。`, tone: 'success' };
          this.interactionCount++; this.pushLog(`协同结果保留 · 热量 ${Math.round(this.heat * 100)}%`);
        }
        this.heldEnergy = null;
      }
      if (!a || !b || step?.state === 'released' || step?.state === 'cancelled') this.duet.reset();
    }
    this.updateHeat(dt);
    for (const [idx, hand] of frame.hands.entries()) {
      const c = this.controls.get(hand.trackingId); if (!c) continue;
      const x = hand.cursor.x * this.width, y = hand.cursor.y * this.height, passPalms = c.grab?.kind !== 'card';
      const over = passPalms ? this.hit(hand) : { primary: 'cards' as const, id: c.grab?.id ?? '' };
      c.primary = over.primary; c.targetId = over.id; c.char = 'idle';
      const p = hand.isPinching;
      if (p && hand.pinchJustStarted && c.pinch.active) c.pinch.cancelled = true;
      let phase: HoldPhase | 'hold' = 'ready';
      if (!(paired && !c.grab && hand.gesture === 'OPEN_PALM')) {
        if (c.pinch.cancelled && !p) c.pinch.active = false;
        phase = advanceHold(c.pinch, p, frame.timestamp, hand.pinchJustStarted);
      }
      if (c.grab) {
        // A confirmed grab continues from the last real point, including during short camera gaps.
        if (c.seenAt === frame.timestamp && !(paired && c.grab.kind === 'card')) this.updateGrab(c, hand, phase);
        else if (phase === 'released') this.finishGrab(c, hand);
        else if (paired) { c.char = 'idle'; }
      } else if (phase === 'engaged') {
        if (paired && hand.gesture === 'OPEN_PALM') {
          c.pinch.engaged = false; c.pinch.cancelled = true; c.effect = '双掌供能中 · 松开或分开可退出';
        } else if (over.primary === 'sliders') {
          const s = this.sliders.find(s => s.id === over.id)!;
          c.grab = { kind: 'slider', id: s.id }; c.downX = x; c.downY = y;
          this.pending = { kind: 'slider', id: s.id, value: s.value, seen: frame.timestamp };
          c.effect = `捕获 ${s.label} · 拖动后松手保存`; c.char = 'active'; soundSynth.playPinchEngage(x / this.width * 2 - 1, 'take-slider');
        } else if (over.primary === 'pads') {
          const pad = this.pads.find(p => p.id === over.id); if (pad) {
            this.triggerPad(pad.id, x, y);
            c.effect = `${pad.label.split(' · ')[0]}已确认`; c.char = 'active';
            c.pinch.engaged = false; c.pinch.cancelled = true;
          }
        } else if (over.primary === 'cards' && !this.gravLock) {
          const card = this.cards.find(c => c.id === over.id); if (card) {
            c.grab = { kind: 'card', id: card.id, x, y }; c.downX = x; c.downY = y; c.char = 'active';
            this.pending = { kind: 'card', id: card.id, x: card.x, y: card.y, seen: frame.timestamp };
            c.effect = `拖动${TITLES[card.id]} · 松手保留`; soundSynth.playPinchEngage(x / this.width * 2 - 1, 'take-card');
          }
        } else { c.char = 'active'; c.effect = over.primary === 'cards' && this.gravLock ? '卡片已锁定 · 控区解除' : '对准滑轨或模式按钮再操作'; }
      } else if (phase === 'released') {
        c.char = 'idle'; c.effect = ''; c.pinch.cancelled = false;
      } else if (phase === 'cancelled') {
        c.char = 'active'; c.effect = '按下太短 · 未触发'; soundSynth.playDenied(x / this.width * 2 - 1, 'short'); c.pinch.cancelled = true;
      } else if (c.pinch.active && hand.isPinching) {
        c.char = 'ready';
      } else if (c.pinch.active) { advanceHold(c.pinch, false, frame.timestamp); c.char = 'idle'; c.effect = ''; c.pinch.cancelled = false; }
      if (!c.grab && c.pinch.cancelled) { c.char = 'active'; }
      // Cursor colours follow the actual interactive role of this hand.
      const color = c.char === 'active' ? '#00ff9d' : c.char === 'ready' ? '#ffbd7a' : (paired && hand.gesture === 'OPEN_PALM') ? '#8bffdc' : '#76dcec';
      let state: PalmAnchor['state'] = c.grab || c.char === 'active' ? 'engaged' : c.char === 'ready' ? 'ready' : (paired && hand.gesture === 'OPEN_PALM') ? 'engaged' : (ds === 'ready' && hand.gesture === 'OPEN_PALM' && !c.pinch.active) ? 'ready' : 'idle';
      const palm: PalmAnchor = { x: hand.palmCenter.x * this.width, y: hand.palmCenter.y * this.height, radius: Math.max(21, Math.min(55, this.width * 0.038)), flexibility: Math.max(0.28, 1 - (hand.fingerCurls[1] + hand.fingerCurls[2] + hand.fingerCurls[3] + hand.fingerCurls[4]) / 4), color, state, gesture: hand.gesture };
      this.placed.set(hand.trackingId, palm);
      c.edge = state === 'engaged' ? 'HOLD' : state === 'ready' ? 'PRESS' : hand.isPinching ? 'PINCH' : '';
      if (idx < this.cursorEls.length) {
        const el = this.cursorEls[idx];
        el.style.display = 'block'; const g = c.grab; const px = g?.kind === 'card' ? g.x : x, py = g?.kind === 'card' ? g.y : y;
        el.style.transform = `translate3d(${px.toFixed(1)}px,${py.toFixed(1)}px,0)`;
        el.className = `air-cursor-el ${c.char} ${c.grab ? 'grabbed' : ''} ${ds === 'engaged' ? 'paired' : ''}`;
      }
    }
    this.simulate(dt); this.renderFx(frame, ds);
    this.syncPower();
  }
  private simulate(dt: number): void {
    // A connected hold stays owned by its gesture until the explicit end-edge is read.
    const palmEngaged = this.duet.current.state === 'engaged' || this.heldEnergy !== null;
    if (!palmEngaged) {
      const editing = [...this.controls.values()].some(c => c.grab?.kind === 'slider' && c.grab.id === 'energy');
      if (!editing) {
        const min = this.overdrive ? 0.28 : 0;
        if (this.power > min) this.changePower(Math.max(min, this.power - dt * (this.overdrive ? 0.018 : 0.18)));
      }
      this.updateHeat(dt);
    }
    const freq = this.sliders.find(s => s.id === 'freq')?.value ?? 0.45;
    this.phase += dt * (6 + freq * 12) * (this.overdrive ? 1.45 : 1);
    for (const c of this.cards) {
      if ([...this.controls.values()].some(o => o.grab?.kind === 'card' && o.grab.id === c.id)) continue;
      if (Math.abs(c.vx) + Math.abs(c.vy) < 1.0) { c.vx = 0; c.vy = 0; continue; }
      c.x += c.vx * dt; c.y += c.vy * dt;
      const limit = this.width - c.width - 14, low = this.height - c.height - 72;
      if (c.x < 14 || c.x > limit) c.vx *= -0.24; if (c.y < this.topSpace() || c.y > low) c.vy *= -0.24;
      this.constrainCard(c); c.vx *= Math.pow(0.018, dt); c.vy *= Math.pow(0.018, dt);
    }
    for (const card of this.cards) card.el.style.transform = `translate3d(${card.x.toFixed(1)}px,${card.y.toFixed(1)}px,0)`;
    for (const s of this.sliders) {
      s.track.classList.toggle('active', [...this.controls.values()].some(c => c.grab?.kind === 'slider' && c.grab.id === s.id));
      s.track.classList.toggle('hover', [...this.controls.values()].some(c => c.primary === 'sliders' && c.targetId === s.id));
      s.ghost.style.height = `${BOUNDS[s.id][1] * 100}%`;
      s.ghost.style.opacity = String(Math.max(0.12, clamp((this.power / 0.92 - 0.04) * 3 + (s.id === 'energy' ? 0.4 : 0), 0, 0.8)));
    }
    if (this.waveA && this.waveB) {
      const a = (5 + this.power * 26) * (0.88 + Math.pow(Math.max(0, this.power), 2) * 0.27), b = 8 + this.heat * 23; let dA = '', dB = '';
      for (let x = 0; x <= 240; x += 7) {
        const env = Math.sin(x / 240 * Math.PI);
        dA += `${x === 0 ? 'M' : 'L'}${x} ${(43 + Math.sin(x * (0.032 + freq * 0.049) + this.phase) * a * env).toFixed(1)} `;
        dB += `${x === 0 ? 'M' : 'L'}${x} ${(44 + Math.sin(x * 0.041 - this.phase * (this.overdrive ? 1.3 : 0.82)) * b * env + (this.heat > 0.79 ? Math.sin(x * 0.25 + this.phase * 1.70) * 2.1 : 0)).toFixed(1)} `;
      }
      this.waveA.setAttribute('d', dA); this.waveB.setAttribute('d', dB); this.waveA.setAttribute('stroke', this.heat > 0.79 ? '#ffb866' : '#00f0ff');
    }
  }
  private renderFx(frame: HandFrame, ds: string): void {
    const ctx = this.fxCtx!; const w = this.width, h = this.height; ctx.clearRect(0, 0, w, h);
    const root = this.root!; const livePair = !!this.duet.current.a.x && ds === 'engaged';
    if (root) this.renderReactor(ctx, w, h, root);
    if (ds === 'ready' || ds === 'engaged') {
      const a = this.duet.current.a, b = this.duet.current.b, ax = a.x * w, ay = a.y * h, bx = b.x * w, by = b.y * h;
      const line = ctx.createLinearGradient(ax, ay, bx, by); line.addColorStop(0, '#74f2e9'); line.addColorStop(0.5, '#e3fff7f0'); line.addColorStop(1, '#74f2e9');
      ctx.save(); ctx.strokeStyle = line; ctx.lineWidth = ds === 'engaged' ? 2.0 : 1.2;
      if (ds === 'ready') ctx.setLineDash([4, 9]);
      ctx.shadowColor = ds === 'engaged' ? '#43ffd4' : '#7ee7ff'; ctx.shadowBlur = ds === 'engaged' ? 10 : 4;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); ctx.restore();
      const mx = (ax + bx) / 2, my = (ay + by) / 2;
      ctx.save(); ctx.fillStyle = 'rgba(3,15,24,.87)'; ctx.strokeStyle = '#9ef1e488'; ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(mx - 59, my - 41, 118, 23, 5); ctx.fill(); ctx.stroke();
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#c5fff2'; ctx.font = '600 10px "Space Grotesk", "Microsoft YaHei", sans-serif';
      ctx.fillText(ds === 'engaged' ? `POWER × ${this.duet.current.progress.toFixed(2)}` : '对齐双掌 · 保持后建立通路', mx, my - 29.5);
      if (livePair) {
        for (let j = 0; j < 9; j++) {
          const t = this.reduced ? (j + 1) / 10 : ((j / 9 + frame.timestamp * 0.000060) % 1);
          const x = ax + (bx - ax) * t, y = ay + (by - ay) * t + Math.sin(t * Math.PI) * 8, env = Math.pow(Math.sin(t * Math.PI), 1.4);
          ctx.fillStyle = '#c2fff0'; ctx.globalAlpha = (0.32 + 0.30 * Math.sin(t * Math.PI)) * (0.65 + this.duet.current.progress / 3); ctx.beginPath(); ctx.arc(x, y, 0.85 + env * 1.1, 0, 2 * Math.PI); ctx.fill();
        }
      }
      ctx.restore();
    }
    if (frame.timestamp - this.sonarAt < 1800) {
      const p = clamp((frame.timestamp - this.sonarAt) / 1000, 0, 1);
      ctx.save(); ctx.strokeStyle = '#79b5ff'; ctx.globalAlpha = (1 - p) * 0.25; ctx.lineWidth = 1; ctx.setLineDash([5, 8]); ctx.beginPath(); ctx.arc(w * 0.55, h * 0.5, 24 + p * Math.max(w, h) * 0.52, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    }
    for (const s of this.sliders) {
      if (!s.track.classList.contains('active')) continue;
      const r = s.track.getBoundingClientRect(); const owner = [...this.controls.values()].find(c => c.grab?.kind === 'slider' && c.grab.id === s.id);
      if (!owner?.latest || !this.placed.has(owner.latest.trackingId)) continue;
      const cx = r.left + r.width / 2, cy = r.bottom - (r.height - 10) * clamp((s.value - BOUNDS[s.id][0]) / (BOUNDS[s.id][1] - BOUNDS[s.id][0]), 0, 1) - 5;
      ctx.save(); ctx.strokeStyle = this.pinchColor(owner); ctx.lineWidth = 1.5; ctx.setLineDash([2, 6]); ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(owner.latest.cursor.x * w, owner.latest.cursor.y * h); ctx.stroke(); ctx.setLineDash([]);
      if (owner.pinch.cancelled) { ctx.fillStyle = '#ffb866'; ctx.font = '600 11px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.textAlign = 'right'; const tag = owner.effect || '已撤回 · 原位保留'; const l = ctx.measureText(tag).width; ctx.fillStyle = 'rgba(24,16,10,.88)'; ctx.beginPath(); ctx.roundRect(cx - l - 22, cy - 31, l + 18, 22, 4); ctx.fill(); ctx.fillStyle = '#ffd399'; ctx.fillText(tag, cx - 12, cy - 20); }
      ctx.restore();
    }
    for (const c of this.controls.values()) {
      const hand = c.latest; if (!hand || c.seenAt !== frame.timestamp) continue;
      const x = c.grab?.kind === 'card' ? c.grab.x : hand.cursor.x * w, y = c.grab?.kind === 'card' ? c.grab.y : hand.cursor.y * h;
      if (c.grab) this.reticle(ctx, x, y, this.pinchColor(c), 9.5 + Math.min(4, Math.max(0, (frame.timestamp - c.pinch.since) / 45)));
      else if (c.primary !== 'stage' && hand.gesture !== 'OPEN_PALM') { ctx.save(); ctx.strokeStyle = c.primary === 'cards' && this.gravLock ? '#9c8367' : '#e9f6fdbb'; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(x, y, 16, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); }
      if (c.char === 'active' || (c.pinch.active && !c.pinch.engaged)) {
        ctx.save(); ctx.fillStyle = 'rgba(4,12,23,.82)'; ctx.strokeStyle = `${this.pinchColor(c)}77`; ctx.lineWidth = 1; ctx.font = '600 10.5px "Space Grotesk", "Microsoft YaHei", sans-serif';
        const lbl = c.pinch.cancelled ? c.effect : c.grab ? c.effect : c.pinch.active && !c.pinch.engaged ? '按住片刻 · 还没确认' : c.effect;
        if (lbl) { const tw = Math.min(224, ctx.measureText(lbl).width); const tx = clamp(x - tw / 2 - 5, 8, Math.max(8, w - tw - 16)), ty = clamp(y + 23, 85, h - 72); ctx.beginPath(); ctx.roundRect(tx, ty, tw + 10, 20, 4); ctx.fill(); ctx.stroke(); ctx.fillStyle = c.pinch.cancelled ? '#ffc38a' : '#d8f3ef'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(lbl, tx + tw / 2 + 5, ty + 10); }
        ctx.restore();
      }
    }
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const r = this.ripples[i]; r.r += (r.to - r.r) * Math.min(1, frame.dt * 9) + frame.dt * 8; r.alpha -= frame.dt * 1.3;
      if (r.alpha <= 0.012 || r.r >= r.to) { this.ripples.splice(i, 1); continue; }
      ctx.save(); ctx.globalAlpha = Math.max(0, r.alpha); ctx.strokeStyle = r.color; ctx.lineWidth = 1.25; ctx.beginPath(); ctx.arc(r.x, r.y, Math.max(2, r.r), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    }
  }
  private pinchColor(c: HandControl): string { if (c.pinch.cancelled) return '#ffba71'; if (c.pinch.active && !c.pinch.engaged) return '#ffe0a8'; if (c.grab?.kind === 'slider' && c.grab.id === 'energy' && this.duet.current.state === 'engaged') return '#ffba71'; return '#00ff9d'; }
  private reticle(ctx: CanvasRenderingContext2D, x: number, y: number, color: string, r: number): void {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4;
    for (let i = 0; i < 4; i++) { const a = i * Math.PI / 2 + this.phase * 0.07; ctx.beginPath(); ctx.arc(x, y, r, a + 0.17, a + 0.98); ctx.stroke(); }
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 2.1, 0, 2 * Math.PI); ctx.fill(); ctx.restore();
  }
  private renderReactor(ctx: CanvasRenderingContext2D, w: number, h: number, root: HTMLElement): void {
    const buf = document.getElementById('telemetry-panel'), top = this.topSpace();
    const sides = [...root.querySelectorAll<HTMLElement>('.air-card')].map(c => { const r = c.getBoundingClientRect(); return { l: r.left, r: r.right, t: r.top, b: r.bottom }; });
    const hot = this.heat > 0.79;
    const log = buf?.classList.contains('collapsed') ? 24 : Math.max(280, buf?.getBoundingClientRect().right ?? 276);
    // Choose the largest wholly free area for the core: hands and particles never disappear beneath a card.
    const cxs = w >= 1120 ? [(log + w * 0.62) / 2, (log + w) / 2, w * 0.56, w * 0.68, w * 0.43] : [w * 0.76, w * 0.28, w * 0.5, w * 0.62];
    const cys = w >= 1120 ? [h * 0.49, h * 0.63, h * 0.71, top + 96] : [h * 0.59, top + 56, h * 0.27, h - 124];
    const base = Math.max(72, Math.min(190, w * 0.119, (h - top - 30) * 0.20));
    let best = { x: cxs[0], y: cys[0], r: base, score: -Number.MAX_VALUE };
    for (const x of cxs) for (const y of cys) for (const ratio of [1, 0.78, 0.56]) {
      const r = base * ratio; let score = 0;
      for (const box of sides) {
        const bx = clamp(x, box.l, box.r), by = clamp(y, box.t, box.b);
        score -= Math.max(0, r * 1.23 - Math.hypot(x - bx, y - by)) * 220;
      }
      for (const p of this.placed.values()) {
        const d = Math.hypot(p.x - x, p.y - y);
        score -= Math.max(0, r * 0.75 + p.radius - d) * 15;
      }
      score -= Math.abs(y - h * 0.48) * 0.036 + Math.abs(x - w * 0.56) * 0.026;
      if (score > best.score) best = { x, y, r, score };
    }
    const r = best.r, x = best.x, y = best.y;
    if (!this.reduced) {
      ctx.save(); ctx.strokeStyle = hot ? '#ff9f75bb' : '#72deedcc'; ctx.globalAlpha = 0.48; ctx.lineWidth = 1.2; ctx.setLineDash([3, 11]); ctx.beginPath(); ctx.arc(x, y, r * 0.68, this.phase * 0.11, this.phase * 0.11 + Math.PI * 2); ctx.stroke(); ctx.restore();
    }
    // Each layer has a purpose: halo = energy level, ring = heat, particles = output flow.
    const glow = ctx.createRadialGradient(x, y, 0, x, y, r * 1.42);
    glow.addColorStop(0, `rgba(${hot ? '255,170,112' : this.overdrive ? '251,174,108' : '96,218,249'},${0.025 + this.power * 0.09})`); glow.addColorStop(0.45, `rgba(5,81,132,${0.035 + this.power * 0.085})`); glow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(x, y, r * 1.42, 0, 2 * Math.PI); ctx.fill();
    ctx.save(); ctx.translate(x, y); ctx.rotate(-0.20);
    const rx = r * 1.21, ry = r * 0.33;
    for (let j = 0; j < 3; j++) { ctx.beginPath(); ctx.ellipse(0, 0, rx * (1 - j * 0.14), ry * (1 - j * 0.13), j * 0.047, 0, Math.PI * 2); ctx.strokeStyle = hot ? 'rgba(255,178,117,.25)' : 'rgba(109,215,240,.21)'; ctx.lineWidth = 0.9; ctx.stroke(); }
    ctx.restore();
    const emission = clamp(0.10 + this.power * 0.93, 0, 1.18);
    for (let i = 0; i < 3; i++) {
      const angle = i * Math.PI * 2 / 3 + 0.43, dir = i % 2 === 0 ? 1 : -1, len = r * (0.89 + i * 0.16);
      const ex = x + Math.cos(angle) * len, ey = y + Math.sin(angle) * len * 0.74;
      ctx.save(); ctx.lineWidth = 0.85; ctx.strokeStyle = `rgba(${hot ? '255,175,112' : '90,215,238'},${0.12 + this.power * 0.24})`;
      ctx.beginPath(); ctx.moveTo(x + Math.cos(angle) * r * 0.48, y + Math.sin(angle) * r * 0.43); ctx.quadraticCurveTo(x + Math.cos(angle + 0.24) * len * 0.69, y + Math.sin(angle) * len * 0.60, ex, ey); ctx.stroke();
      const n = Math.max(3, Math.round(4 + emission * 10));
      for (let j = 0; j < n; j++) {
        const t = this.reduced ? (j + 0.5) / n : (j / n + this.phase * 0.045 * dir + i * 0.13) % 1;
        const bend = Math.sin(t * 2 * Math.PI) * len * 0.033 * (i === 2 ? 1.7 : 0.65);
        const px = x + Math.cos(angle) * len * t + Math.cos(angle + Math.PI / 2) * bend + Math.sin(t * 11 + i) * r * 0.029;
        const py = y + Math.sin(angle) * len * t * 0.74 - Math.sin(angle + Math.PI / 2) * bend + Math.sin(t * 5 + i) * r * 0.027;
        ctx.globalAlpha = Math.sin(t * Math.PI) * (0.24 + this.power * 0.53); ctx.fillStyle = hot ? '#ffb37c' : this.overdrive ? '#ffe0a8' : '#83e9fa';
        const dot = Math.min(3.1, (this.overdrive ? 2.1 : 1.4) + (j % 5 === 0 ? 0.8 : 0));
        ctx.beginPath(); ctx.arc(px, py, dot * (0.8 + 0.28 * Math.sin(i + j)), 0, 2 * Math.PI); ctx.fill();
      }
      ctx.restore();
    }
    ctx.save(); ctx.translate(x, y); ctx.rotate(this.reduced ? 0.14 : 0.14 + this.phase * 0.055);
    const coreR = r * (0.34 + this.power * 0.125);
    const core = ctx.createRadialGradient(0, 0, 0, 0, 0, coreR * 1.40);
    core.addColorStop(0, `rgba(219,255,255,${0.38 + this.power * 0.61})`); core.addColorStop(0.26, hot ? '#ffc187' : this.overdrive ? '#ffc58b' : '#7eebf5'); core.addColorStop(0.62, hot ? 'rgba(240,121,67,.36)' : 'rgba(0,156,213,.24)'); core.addColorStop(1, 'rgba(0,140,190,0)');
    ctx.fillStyle = core; ctx.beginPath(); ctx.arc(0, 0, Math.max(10, coreR * 1.40), 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = hot ? '#ffbb8b' : '#99f2ef'; ctx.globalAlpha = 0.33 + this.power * 0.38; ctx.lineWidth = 0.9;
    for (let i = 0; i < 3; i++) { const a = i * Math.PI * 2 / 3; ctx.beginPath(); ctx.ellipse(0, 0, r * 0.22, r * 0.097, a, 0, Math.PI * 2); ctx.stroke(); }
    ctx.globalAlpha = 1;
    for (let i = 0; i < 28; i++) {
      const u = i / 28, a = u * Math.PI * 2;
      ctx.fillStyle = hot ? '#ffd5a8' : '#c4f9ff'; ctx.globalAlpha = 0.17 + this.power * 0.57; ctx.beginPath(); ctx.arc(Math.cos(a) * r * 0.52, Math.sin(a) * r * 0.52, 0.68 + (i % 6 === 0 ? 0.65 : 0), 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1; ctx.restore();
    ctx.save(); ctx.translate(x, y - r * 1.16); ctx.textAlign = 'center'; ctx.font = '500 9.5px "JetBrains Mono",ui-monospace,monospace';
    ctx.fillStyle = 'rgba(4,14,26,.55)'; ctx.beginPath(); ctx.roundRect(-62, -10, 124, 22, 4); ctx.fill();
    ctx.fillStyle = hot ? '#ffc28e' : '#86cfdb'; ctx.fillText(`CORE  /  ${(this.heat * 100).toFixed(0).padStart(2, '0')}% HEAT`, 0, 4); ctx.restore();
    // Heat arcs are complete at the low end and shrink with throttling intervention.
    const meter = r * 0.94;
    ctx.save(); ctx.translate(x, y);
    for (let j = 0; j < 6; j++) { const a = j * Math.PI / 3 + 0.12; ctx.beginPath(); ctx.strokeStyle = hot ? '#ffbd8b' : '#7ddddb'; ctx.globalAlpha = 0.36 + 0.23 * this.power; ctx.lineWidth = 1.3; ctx.arc(0, 0, meter, a, a + 0.24 + this.heat * 0.48); ctx.stroke(); }
    ctx.restore();
  }
  public inspectPalm(trackingId: number): PalmAnchor | undefined { return this.placed.get(trackingId); }
  public inspectHand(trackingId: number): AirLook {
    const c = this.controls.get(trackingId), p = this.placed.get(trackingId);
    if (!c?.latest || !p) return { color: '#6a91a4', state: 'idle', action: '将手置入取景范围' };
    return { color: p.color, state: p.state, action: c.effect || this.defaultEffect(c, p.state, this.duet.current.state) };
  }
  private defaultEffect(c: HandControl, state: string, ds = ''): string {
    if (state === 'engaged' && !c.grab) return ds === 'engaged' ? '供能通路已锁定 · 开合双手' : '已握住 · 拖动调节';
    if (state === 'ready' && !c.pinch.active) return '双掌对齐中 · 保持片刻';
    if (c.primary === 'sliders') return '捏合滑轨 · 上下拖动后松手';
    if (c.primary === 'pads') return '捏合后保持，松开确认一次';
    if (c.primary === 'cards') return this.gravLock ? '卡片已锁定 · 控区解除' : '捏合卡片 · 拖动后松手';
    if (c.latest?.gesture === 'FIST') return '握拳不触发命令 · 松手退开';
    if (c.latest?.gesture === 'OPEN_PALM') return '两掌相对，保持对齐';
    return c.latest?.gesture === 'UNKNOWN' ? '保持整只手在取景框内' : '移动准星 · 捏合确认';
  }
  public describeContext(): string {
    for (const c of this.controls.values()) if (c.seenAt === this.frameNow) return this.defaultEffect(c, c.grab ? 'engaged' : this.placed.get(c.latest?.trackingId ?? -1)?.state ?? 'idle', this.duet.current.state);
    return '移动手掌或鼠标定位；捏合可调控件，双掌对齐后可协同供能。';
  }
  public onCanvasBackdrop(_visible: boolean): void {}
  public getCurrentLine(): string { return this.describeContext(); }
  public getNotice() { const n = this.notice; this.notice = null; return n; }
  public resetGesture(): void {
    this.cancelPending(); this.duet.reset(); this.heldEnergy = null;
    for (const c of this.controls.values()) { c.grab = null; c.pinch = idleHold(); c.effect = ''; c.edge = ''; }
    soundSynth.cancelAll();
  }
  public resize(width: number, height: number): void {
    const prevW = this.width, prevH = this.height; this.width = Math.max(1, width); this.height = Math.max(1, height);
    if (this.fxCanvas) { const dpr = Math.min(window.devicePixelRatio || 1, 1.5); this.fxCanvas.width = Math.round(this.width * dpr); this.fxCanvas.height = Math.round(this.height * dpr); this.fxCtx?.setTransform(dpr, 0, 0, dpr, 0, 0); }
    if (this.cards.length && (prevW !== width || prevH !== height)) { this.measureCards(); this.syncPower(); }
  }
  public unmount(): void { this.resetGesture(); this.root?.remove(); this.root = null; this.fxCanvas = null; this.fxCtx = null; this.waveA = null; this.waveB = null; this.powerEl = null; this.objectiveEl = null; this.statusEl = null; this.logBox = null; this.cursorEls = []; this.controls.clear(); this.placed.clear(); }
  public getGuide(): GestureGuideItem[] { return [
    { gesture: '捏合滑轨', action: '上下拖动；松手保存，中途变拳或丢手则撤回' },
    { gesture: '捏合卡片', action: '握住后拖到别处；松手保留位置，锁定后不可挪动' },
    { gesture: '保持捏合', action: '短按按钮片刻，松开只执行一次；复位不改设定' },
    { gesture: '双掌相对', action: '保持对齐后建立通路，开合改变供能与散热' },
  ]; }
  public getTelemetry(): TelemetryItem[] { return [
    { label: '输出 / 热负荷', value: `${(this.power * 9.8).toFixed(1)} TW · ${Math.round(this.heat * 100)}%` },
    { label: '供能模式', value: this.duet.current.state === 'engaged' ? `协同 ×${this.duet.current.progress.toFixed(2)}` : this.duet.current.state === 'ready' ? '等待对齐' : this.overdrive ? '超频' : this.heat > 0.79 ? '热节流' : '常态' },
    { label: '卡片状态', value: this.gravLock ? '锁定' : `${this.cards.filter(c => c.el.classList.contains('grabbed')).length} 抓取中` },
    { label: '已确认操作', value: String(this.interactionCount) },
  ]; }
}

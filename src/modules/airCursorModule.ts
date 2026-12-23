import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, TelemetryItem } from '../types/hand';

interface FloatingCard {
  id: string;
  el: HTMLElement;
  x: number;
  y: number;
  vx: number;
  vy: number;
  homeX: number;
  homeY: number;
  width: number;
  height: number;
}

interface SliderControl {
  id: string;
  label: string;
  unit: string;
  value: number; // 0..1
  /** target centre without drift */
  baseTarget: number;
  /** target centre currently shown (base + drift) */
  target: number;
  /** band half-width configured per stage */
  baseHalf: number;
  aligned: boolean;
  rowEl: HTMLElement;
  trackEl: HTMLElement;
  fillEl: HTMLElement;
  targetEl: HTMLElement;
  valEl: HTMLElement;
  lastValText: string;
  lastFillPct: number;
  lastLeftPct: number;
  lastWidthPct: number;
}

type PadId = 'overdrive' | 'gravlock' | 'sonar' | 'reset';

interface PadControl {
  id: PadId;
  label: string;
  el: HTMLElement;
  subEl: HTMLElement;
  /** seconds left of a timed buff (overdrive / grav lock) */
  activeLeft: number;
  /** seconds until the pad can be used again */
  cooldown: number;
  /** short visual pulse for instant pads */
  flash: number;
  lastSub: string;
  lastOn: boolean;
  lastCooling: boolean;
}

interface Ripple {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  alpha: number;
  color: string;
  width: number;
}

interface GrabState {
  handId: number;
  type: 'card' | 'slider';
  targetId: string;
  offsetX: number;
  offsetY: number;
  startPx: number;
  startValue: number;
}

const HOLD_NEED = 0.8;
const OD_DURATION = 8;
const OD_TOTAL = 14;
const GRAV_DURATION = 8;
const GRAV_TOTAL = 14;
const SONAR_CD = 12;
const RESET_CD = 4;
const SONAR_PULL = 0.45;
const BEST_KEY = 'kinetic-lab.mod01.best';

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function inRect(px: number, py: number, r: DOMRect): boolean {
  return px >= r.left && px <= r.right && py >= r.top && py <= r.bottom;
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

/**
 * MOD-01 "隔空操控台" — now a reactor calibration game rather than a free-form demo:
 *
 *  - Each stage assigns a target band on all three sliders. Pinch-drag sliders into their bands;
 *    when all three are aligned simultaneously, hold steady for HOLD_NEED to score.
 *  - Speed and precision both pay: base + precision bonus + time bonus, multiplied by the combo
 *    streak and by Overdrive (×2).
 *  - Tactical pads are timed tools with cooldowns instead of plain toggles:
 *      OVERDRIVE  score ×2, bands 28% narrower
 *      GRAV LOCK  freezes drifting targets (stage 2+) and cards for 8 s
 *      SONAR      instantly pulls every slider 45% toward its target
 *      RESET      re-rolls the current stage and returns cards home
 *  - Gestures: VICTORY = Overdrive, FIST = reset + re-roll, POINT = scan pulse.
 *  - Sliders use relative dragging so pinching never makes the value jump.
 */
export class AirCursorModule implements ExperimentModule {
  public readonly id = 'air-ui';
  public readonly code = 'MOD-01';
  public readonly title = '隔空操控台';
  public readonly subtitle = 'FUSION CALIBRATION';

  private root: HTMLElement | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;
  private wavePathA: SVGPathElement | null = null;
  private wavePathB: SVGPathElement | null = null;
  private logBox: HTMLElement | null = null;
  private cursorEls: HTMLElement[] = [];
  private reactorCard: FloatingCard | null = null;

  private missionEl: HTMLElement | null = null;
  private elStage: HTMLElement | null = null;
  private elTimer: HTMLElement | null = null;
  private elScore: HTMLElement | null = null;
  private elHint: HTMLElement | null = null;
  private missionFill: HTMLElement | null = null;

  private width = 1280;
  private height = 720;
  private compact = false;
  private fourCol = false;
  private topBound = 74;
  private layoutReady = false;
  private cards: FloatingCard[] = [];
  private sliders: SliderControl[] = [];
  private pads: PadControl[] = [];
  private grabs = new Map<number, GrabState>();
  private ripples: Ripple[] = [];
  private logs: Array<{ time: string; msg: string }> = [];
  private rectCache = new Map<Element, DOMRect>();

  // ---- game state ----
  private stage = 1;
  private stageLimit = 16;
  private stageTime = 16;
  private overtime = false;
  private hold = 0;
  private clearingLeft = 0;
  private clearGained = 0;
  private score = 0;
  private best = 0;
  private streak = 0;
  private driftPhase = 0;
  private interactionCount = 0;
  private lastVictoryTrigger = 0;
  private lastFistTrigger = 0;
  private lastPointPulse = 0;

  // UI change guards (avoid redundant DOM writes)
  private lastStageText = '';
  private lastTimerText = '';
  private lastTimerLow = false;
  private lastScoreText = '';
  private lastHint = '';
  private lastBarPct = -1;
  private lastReady = false;
  private lastOdClass = false;

  private phase = 0;

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth;
    this.height = container.clientHeight || window.innerHeight;
    this.cards = [];
    this.sliders = [];
    this.pads = [];
    this.grabs.clear();
    this.ripples = [];
    this.logs = [];
    this.layoutReady = false;
    this.reactorCard = null;
    this.best = this.loadBest();

    const stage = document.createElement('div');
    stage.className = 'air-stage';
    this.root = stage;

    // Background kinetic FX canvas
    const fxCanvas = document.createElement('canvas');
    fxCanvas.className = 'air-fx-canvas';
    stage.appendChild(fxCanvas);
    this.fxCanvas = fxCanvas;
    this.fxCtx = fxCanvas.getContext('2d');

    // Card 1: Core Reactor Sliders + calibration mission strip
    const reactorCard = this.createCard('reactor', 'REACTOR // TUNER', 'PINCH SLIDERS', 0, 0);
    reactorCard.el.classList.add('air-card--reactor');
    this.reactorCard = reactorCard;
    reactorCard.el.insertAdjacentHTML(
      'beforeend',
      `
      <div class="air-mission">
        <div class="air-mission-row">
          <span class="m-stage">LVL 01</span>
          <span class="m-timer">--</span>
          <span class="m-score">0 ×1.0</span>
        </div>
        <div class="air-mission-bar"><div class="m-fill"></div></div>
        <div class="air-mission-hint">捏合滑块对准靶区 0/3</div>
      </div>
      `
    );
    this.missionEl = reactorCard.el.querySelector('.air-mission');
    this.elStage = reactorCard.el.querySelector('.m-stage');
    this.elTimer = reactorCard.el.querySelector('.m-timer');
    this.elScore = reactorCard.el.querySelector('.m-score');
    this.elHint = reactorCard.el.querySelector('.air-mission-hint');
    this.missionFill = reactorCard.el.querySelector('.m-fill');

    const sliderWrap = document.createElement('div');
    sliderWrap.className = 'air-slider-group';
    const sliderDefs = [
      { id: 'energy', label: '量子输出功率', unit: 'TW', initial: 0.68 },
      { id: 'freq', label: '谐振频率调制', unit: 'Hz', initial: 0.44 },
      { id: 'shield', label: '偏导护盾强度', unit: '%', initial: 0.82 },
    ];
    for (const def of sliderDefs) {
      const row = document.createElement('div');
      row.className = 'air-slider-row';
      row.dataset.slider = def.id;
      row.innerHTML = `
        <div class="air-slider-meta">
          <span>${def.label}</span>
          <span class="s-val"></span>
        </div>
        <div class="air-slider-track">
          <div class="air-slider-fill"></div>
          <div class="air-slider-target"></div>
        </div>
      `;
      const trackEl = row.querySelector('.air-slider-track') as HTMLElement;
      const fillEl = row.querySelector('.air-slider-fill') as HTMLElement;
      const targetEl = row.querySelector('.air-slider-target') as HTMLElement;
      const valEl = row.querySelector('.s-val') as HTMLElement;
      const ctrl: SliderControl = {
        id: def.id,
        label: def.label,
        unit: def.unit,
        value: def.initial,
        baseTarget: 0.5,
        target: 0.5,
        baseHalf: 0.05,
        aligned: false,
        rowEl: row,
        trackEl,
        fillEl,
        targetEl,
        valEl,
        lastValText: '',
        lastFillPct: -1,
        lastLeftPct: -1,
        lastWidthPct: -1,
      };
      this.sliders.push(ctrl);
      sliderWrap.appendChild(row);
    }
    reactorCard.el.appendChild(sliderWrap);

    // Card 2: Neural Oscilloscope (signal gets cleaner as channels align)
    const waveCard = this.createCard('scope', 'NEURAL // SCOPE', 'LIVE SIGNAL', 0, 0);
    waveCard.el.insertAdjacentHTML(
      'beforeend',
      `
      <svg class="air-wave-svg" viewBox="0 0 240 92" preserveAspectRatio="none">
        <line x1="0" y1="46" x2="240" y2="46" stroke="rgba(0,240,255,0.16)" stroke-dasharray="4 4" />
        <path class="wave-b" fill="none" stroke="rgba(0,255,157,0.55)" stroke-width="1.5" />
        <path class="wave-a" fill="none" stroke="#00f0ff" stroke-width="2.1" />
      </svg>
      <div style="margin-top:8px;font-family:var(--font-mono);font-size:10px;color:var(--text-dim);display:flex;justify-content:space-between;">
        <span>CH-A: HARMONIC</span>
        <span>CH-B: PHASE LOCK</span>
      </div>
      `
    );
    this.wavePathA = waveCard.el.querySelector('.wave-a');
    this.wavePathB = waveCard.el.querySelector('.wave-b');

    // Card 3: Tactical pads (timed tools with cooldowns)
    const padCard = this.createCard('matrix', 'TACTICAL // PADS', 'PINCH TOOL', 0, 0);
    const padGrid = document.createElement('div');
    padGrid.className = 'air-toggle-grid';
    const padDefs: Array<{ id: PadId; label: string }> = [
      { id: 'overdrive', label: '超频模式' },
      { id: 'gravlock', label: '引力锁定' },
      { id: 'sonar', label: '声呐脉冲' },
      { id: 'reset', label: '复位阵列' },
    ];
    for (const def of padDefs) {
      const padEl = document.createElement('div');
      padEl.className = 'air-pad';
      padEl.dataset.pad = def.id;
      padEl.innerHTML = `<span class="air-pad-name">${def.label}</span><span class="air-pad-sub">READY</span>`;
      padGrid.appendChild(padEl);
      this.pads.push({
        id: def.id,
        label: def.label,
        el: padEl,
        subEl: padEl.querySelector('.air-pad-sub') as HTMLElement,
        activeLeft: 0,
        cooldown: 0,
        flash: 0,
        lastSub: '',
        lastOn: false,
        lastCooling: false,
      });
    }
    padCard.el.appendChild(padGrid);

    // Card 4: Diagnostic / event log
    const logCard = this.createCard('logs', 'EVENT // STREAM', 'DRAG CARD', 0, 0);
    const logBox = document.createElement('div');
    logBox.className = 'air-log-box';
    logCard.el.appendChild(logBox);
    this.logBox = logBox;

    // 2 Air Cursor reticles
    this.cursorEls = [0, 1].map(() => {
      const el = document.createElement('div');
      el.className = 'air-cursor-el';
      stage.appendChild(el);
      return el;
    });

    container.appendChild(stage);
    this.resize(this.width, this.height);
    this.initStage();
    this.pushLog('SYS', '校准协议上线：捏合滑块对准橙色靶区，三路齐平保持稳定');
    this.pushLog('SYS', `历史最高 ${this.best} 分`);
  }

  // ---------------------------------------------------------------------------
  // Layout
  // ---------------------------------------------------------------------------

  private getTopInset(): number {
    const raw = getComputedStyle(document.documentElement).getPropertyValue('--hud-top-offset');
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
    return this.compact ? 132 : 68;
  }

  /**
   * Places the four holographic cards for the current viewport:
   * - desktop: two-column layout with the left telemetry gutter
   * - phone portrait: compact 2x2 grid
   * - phone landscape: single row of four cards
   */
  private relayoutCards(reset: boolean): void {
    if (this.cards.length === 0) return;
    const compact = this.width <= 860;
    const fourCol = compact && this.width >= 700 && this.height <= 520;
    const gap = 8;
    let cardW = 264;
    let topBound = 74;
    const top = compact ? this.getTopInset() + 6 : 0;

    if (compact) {
      topBound = top;
      cardW = fourCol
        ? Math.floor((this.width - 16 - gap * 3) / 4)
        : Math.floor((this.width - 16 - gap) / 2);
    }

    // Width first, then measure real heights so the rows never overlap
    for (const c of this.cards) {
      c.el.style.width = `${cardW}px`;
      c.width = cardW;
      const h = c.el.offsetHeight;
      if (h > 0) c.height = h;
    }
    const hOf = (id: string): number => {
      const c = this.cards.find((x) => x.id === id);
      return c ? c.height : 150;
    };

    const positions: Record<string, { x: number; y: number }> = {};
    if (compact) {
      const margin = 8;
      if (fourCol) {
        this.cards.forEach((c, i) => {
          positions[c.id] = { x: margin + i * (cardW + gap), y: top };
        });
      } else {
        const row2Y = top + Math.max(hOf('reactor'), hOf('scope')) + gap;
        positions.reactor = { x: margin, y: top };
        positions.scope = { x: margin + cardW + gap, y: top };
        positions.matrix = { x: margin, y: row2Y };
        positions.logs = { x: margin + cardW + gap, y: row2Y };
      }
    } else {
      const safeLeft = Math.min(315, Math.max(24, this.width * 0.25));
      const usableW = Math.max(540, this.width - safeLeft - 36);
      const col1 = safeLeft + Math.max(12, usableW * 0.06);
      const col2 = safeLeft + Math.max(305, usableW * 0.52);
      const row1 = 96;
      const naturalRow2 = row1 + Math.max(hOf('reactor'), hOf('scope')) + 20;
      const maxRow2 = Math.max(row1 + 110, this.height - 56 - Math.max(hOf('matrix'), hOf('logs')));
      const row2 = Math.min(naturalRow2, maxRow2);
      positions.reactor = { x: col1, y: row1 };
      positions.scope = { x: col2, y: row1 };
      positions.matrix = { x: col1, y: row2 };
      positions.logs = { x: col2, y: row2 };
    }

    this.compact = compact;
    this.fourCol = fourCol;
    this.topBound = topBound;

    for (const c of this.cards) {
      const p = positions[c.id] ?? { x: 8, y: topBound };
      const atHome = Math.abs(c.x - c.homeX) < 2 && Math.abs(c.y - c.homeY) < 2;
      c.homeX = p.x;
      c.homeY = p.y;
      if (reset || atHome) {
        c.x = p.x;
        c.y = p.y;
        c.vx = 0;
        c.vy = 0;
      } else {
        const marginX = compact ? 8 : 16;
        const bottomMargin = compact ? 12 : 56;
        c.x = Math.max(marginX, Math.min(Math.max(marginX, this.width - c.width - marginX), c.x));
        c.y = Math.max(topBound, Math.min(Math.max(topBound, this.height - c.height - bottomMargin), c.y));
      }
      c.el.style.transform = `translate3d(${c.x.toFixed(1)}px, ${c.y.toFixed(1)}px, 0)`;
    }
    this.layoutReady = true;
  }

  private createCard(
    id: string,
    title: string,
    tag: string,
    x: number,
    y: number
  ): FloatingCard {
    const el = document.createElement('section');
    el.className = 'air-card';
    el.dataset.card = id;
    el.innerHTML = `
      <div class="air-card-header">
        <span class="air-card-title">${title}</span>
        <span class="air-card-tag">${tag}</span>
      </div>
    `;
    this.root?.appendChild(el);

    const card: FloatingCard = {
      id,
      el,
      x,
      y,
      vx: 0,
      vy: 0,
      homeX: x,
      homeY: y,
      width: 264,
      height: 205,
    };
    el.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    this.cards.push(card);
    return card;
  }

  // ---------------------------------------------------------------------------
  // Calibration game logic
  // ---------------------------------------------------------------------------

  private pad(id: PadId): PadControl | undefined {
    return this.pads.find((p) => p.id === id);
  }

  private isOverdrive(): boolean {
    return (this.pad('overdrive')?.activeLeft ?? 0) > 0;
  }

  private isGravLock(): boolean {
    return (this.pad('gravlock')?.activeLeft ?? 0) > 0;
  }

  private scoreMultiplier(): number {
    return 1 + Math.min(this.streak, 8) * 0.25;
  }

  private formatMult(m: number): string {
    return (Math.round(m * 100) / 100).toFixed(2).replace(/0$/, '');
  }

  private effHalf(s: SliderControl): number {
    return s.baseHalf * (this.isOverdrive() ? 0.72 : 1);
  }

  private loadBest(): number {
    try {
      const raw = window.localStorage.getItem(BEST_KEY);
      const n = raw ? parseInt(raw, 10) : 0;
      return Number.isFinite(n) && n > 0 ? n : 0;
    } catch {
      return 0;
    }
  }

  private saveBest(): void {
    try {
      window.localStorage.setItem(BEST_KEY, String(this.best));
    } catch {
      // storage may be unavailable (private mode); best score stays in memory
    }
  }

  /** Sets up the current stage: timer, band widths and fresh targets away from current values. */
  private initStage(): void {
    this.stageLimit = Math.max(9, 16 - (this.stage - 1) * 0.7);
    this.stageTime = this.stageLimit;
    this.overtime = false;
    this.hold = 0;
    this.driftPhase = 0;
    const half = Math.max(0.03, 0.058 - (this.stage - 1) * 0.0035);
    for (const s of this.sliders) {
      s.baseHalf = half;
      s.aligned = false;
      s.rowEl.classList.remove('aligned');
      s.trackEl.classList.remove('aligned');
      let t = 0.16 + Math.random() * 0.68;
      for (let k = 0; k < 10 && Math.abs(t - s.value) < half * 2.4; k++) {
        t = 0.16 + Math.random() * 0.68;
      }
      s.baseTarget = t;
      s.target = t;
    }
    this.updateTargetPositions();
    for (const s of this.sliders) this.syncSliderVisual(s);
    this.updateMissionUi(true);
  }

  /** Stage 2+ makes targets drift slowly; GRAV LOCK freezes the drift phase. */
  private updateTargetPositions(): void {
    const amp = this.stage >= 2 ? Math.min(0.05, 0.012 + (this.stage - 2) * 0.007) : 0;
    for (let i = 0; i < this.sliders.length; i++) {
      const s = this.sliders[i];
      const off =
        amp > 0 ? amp * Math.sin(this.driftPhase * (0.85 + i * 0.17) + i * 1.9 + this.stage) : 0;
      s.target = Math.max(0.06, Math.min(0.94, s.baseTarget + off));
    }
  }

  private syncSliderVisual(s: SliderControl): void {
    const v = clamp01(s.value);
    let valText: string;
    if (s.id === 'energy') valText = `${(v * 9.8).toFixed(1)} ${s.unit}`;
    else if (s.id === 'freq') valText = `${Math.round(20 + v * 180)} ${s.unit}`;
    else valText = `${Math.round(v * 100)}${s.unit}`;
    if (valText !== s.lastValText) {
      s.valEl.textContent = valText;
      s.lastValText = valText;
    }
    const pct = v * 100;
    if (Math.abs(pct - s.lastFillPct) >= 0.4) {
      s.fillEl.style.width = `${pct.toFixed(1)}%`;
      s.lastFillPct = pct;
    }
    const eff = this.effHalf(s);
    const leftPct = Math.max(0, (s.target - eff) * 100);
    const widthPct = Math.max(2, Math.min(100, eff * 200));
    if (Math.abs(leftPct - s.lastLeftPct) >= 0.12 || Math.abs(widthPct - s.lastWidthPct) >= 0.12) {
      s.targetEl.style.left = `${leftPct.toFixed(1)}%`;
      s.targetEl.style.width = `${widthPct.toFixed(1)}%`;
      s.lastLeftPct = leftPct;
      s.lastWidthPct = widthPct;
    }
  }

  private updatePadUi(p: PadControl): void {
    let sub = 'READY';
    if (p.activeLeft > 0) sub = `${Math.ceil(p.activeLeft)}s`;
    else if (p.cooldown > 0) sub = `${Math.ceil(p.cooldown)}s`;
    if (sub !== p.lastSub) {
      p.subEl.textContent = sub;
      p.lastSub = sub;
    }
    const cooling = p.activeLeft <= 0 && p.cooldown > 0;
    if (cooling !== p.lastCooling) {
      p.el.classList.toggle('cooling', cooling);
      p.lastCooling = cooling;
    }
    const on = p.activeLeft > 0 || p.flash > 0;
    if (on !== p.lastOn) {
      p.el.classList.toggle('on', on);
      p.lastOn = on;
    }
  }

  private updateMissionUi(force = false): void {
    if (!this.missionEl || !this.elStage || !this.elTimer || !this.elScore || !this.elHint || !this.missionFill) {
      return;
    }
    const mult = this.scoreMultiplier();
    const clearing = this.clearingLeft > 0;
    const allAligned = this.sliders.length > 0 && this.sliders.every((s) => s.aligned);

    const stageText = `LVL ${pad2(this.stage)}`;
    if (force || stageText !== this.lastStageText) {
      this.elStage.textContent = stageText;
      this.lastStageText = stageText;
    }

    const timerText = clearing ? 'OK' : this.overtime ? '超时' : `${Math.max(0, this.stageTime).toFixed(1)}s`;
    if (force || timerText !== this.lastTimerText) {
      this.elTimer.textContent = timerText;
      this.lastTimerText = timerText;
    }
    const timerLow = this.overtime || (!clearing && this.stageTime < 4);
    if (force || timerLow !== this.lastTimerLow) {
      this.elTimer.classList.toggle('low', timerLow);
      this.lastTimerLow = timerLow;
    }

    const scoreText = `${this.score} ×${this.formatMult(mult)}`;
    if (force || scoreText !== this.lastScoreText) {
      this.elScore.textContent = scoreText;
      this.lastScoreText = scoreText;
    }

    let hint: string;
    if (clearing) hint = `校准完成 +${this.clearGained}`;
    else if (allAligned) hint = `保持稳定 ${Math.round(Math.min(1, this.hold / HOLD_NEED) * 100)}%`;
    else {
      const n = this.sliders.filter((s) => s.aligned).length;
      hint = `捏合滑块对准靶区 ${n}/3`;
    }
    if (force || hint !== this.lastHint) {
      this.elHint.textContent = hint;
      this.lastHint = hint;
    }

    let pct = 0;
    if (clearing) pct = 100;
    else if (allAligned) pct = Math.min(100, (this.hold / HOLD_NEED) * 100);
    const pctR = Math.round(pct);
    if (force || pctR !== this.lastBarPct) {
      this.missionFill.style.width = `${pctR}%`;
      this.lastBarPct = pctR;
    }

    const ready = allAligned && !clearing;
    if (force || ready !== this.lastReady) {
      this.missionEl.classList.toggle('ready', ready);
      this.reactorCard?.el.classList.toggle('aligned', allAligned);
      this.reactorCard?.el.classList.toggle('clearing', clearing);
      this.lastReady = ready;
    }

    const od = this.isOverdrive();
    if (force || od !== this.lastOdClass) {
      this.root?.classList.toggle('overdrive', od);
      this.lastOdClass = od;
    }
  }

  private completeStage(): void {
    const mult = this.scoreMultiplier();
    let precision = 0;
    for (const s of this.sliders) {
      precision += 1 - Math.min(1, Math.abs(s.value - s.target) / Math.max(0.001, this.effHalf(s)));
    }
    precision /= Math.max(1, this.sliders.length);
    const base = 100 + this.stage * 20;
    const precisionBonus = Math.round(100 * precision);
    const timeBonus = this.overtime ? 0 : Math.round((this.stageTime / this.stageLimit) * 80);
    const overdriven = this.isOverdrive();
    const gained = Math.round((base + precisionBonus + timeBonus) * mult * (overdriven ? 2 : 1));

    this.score += gained;
    if (this.score > this.best) {
      this.best = this.score;
      this.saveBest();
    }
    this.streak = this.overtime ? 0 : Math.min(12, this.streak + 1);
    this.clearingLeft = 0.95;
    this.clearGained = gained;
    this.hold = HOLD_NEED;
    this.grabs.clear();

    soundSynth.playClear();
    const rc = this.reactorCard;
    if (rc) this.spawnRipple(rc.x + rc.width / 2, rc.y + rc.height / 2, '#00ff9d', 320, 3);
    this.pushLog(
      'CLEAR',
      `LVL ${this.stage} 校准完成 +${gained}${overdriven ? ' (超频×2)' : ''}`
    );
    this.updateMissionUi(true);
  }

  private triggerPad(pad: PadControl, px: number, py: number): boolean {
    if (this.clearingLeft > 0) return false;
    if (pad.cooldown > 0) {
      soundSynth.playTick(200, 0.06, 0.03);
      this.pushLog('LOCK', `${pad.label} 冷却中 ${Math.ceil(pad.cooldown)}s`);
      return false;
    }
    this.interactionCount++;
    if (pad.id === 'overdrive') {
      pad.activeLeft = OD_DURATION;
      pad.cooldown = OD_TOTAL;
      this.pushLog('PAD', `超频模式：得分×2，靶区收窄 ${OD_DURATION}s`);
      soundSynth.playPulse();
      this.spawnRipple(px, py, '#ff3366', 240, 3);
    } else if (pad.id === 'gravlock') {
      pad.activeLeft = GRAV_DURATION;
      pad.cooldown = GRAV_TOTAL;
      this.pushLog('PAD', `引力锁定：目标漂移与卡片冻结 ${GRAV_DURATION}s`);
      soundSynth.playPinchEngage();
      this.spawnRipple(px, py, '#00ff9d', 180, 2);
    } else if (pad.id === 'sonar') {
      pad.cooldown = SONAR_CD;
      pad.flash = 0.3;
      for (const s of this.sliders) {
        s.value = clamp01(s.value + (s.target - s.value) * SONAR_PULL);
      }
      this.pushLog('SONAR', '声呐脉冲：三路滑块向靶位吸附 45%');
      soundSynth.playPulse();
      this.spawnRipple(px, py, '#00f0ff', 220, 2);
    } else if (pad.id === 'reset') {
      pad.cooldown = RESET_CD;
      pad.flash = 0.25;
      this.resetCardPositions();
      this.initStage();
      this.pushLog('SYS', `重新校准 LVL ${pad2(this.stage)}：目标已重掷，卡片归位`);
      soundSynth.playModeSwitch();
      this.spawnRipple(px, py, '#ffb800', 200, 2);
    }
    this.updatePadUi(pad);
    return true;
  }

  private resetCardPositions(): void {
    for (const c of this.cards) {
      c.x = c.homeX;
      c.y = c.homeY;
      c.vx = 0;
      c.vy = 0;
    }
  }

  // ---------------------------------------------------------------------------
  // Per-frame update
  // ---------------------------------------------------------------------------

  public update(frame: HandFrame): void {
    if (!this.root) return;
    const dt = Math.min(Math.max(frame.dt, 0), 0.05);
    this.rectCache.clear();

    // clear transient hover states
    this.cards.forEach((c) => c.el.classList.remove('hovered', 'grabbed'));
    this.sliders.forEach((s) => s.rowEl.classList.remove('hovered', 'active'));
    this.pads.forEach((p) => p.el.classList.remove('hovered'));

    // 1. hands drive cursor, gestures, grabs and button presses
    this.handleHands(frame);

    // 2. pad timers always tick (also during the stage-clear flash)
    for (const p of this.pads) {
      if (p.activeLeft > 0) p.activeLeft = Math.max(0, p.activeLeft - dt);
      if (p.cooldown > 0) p.cooldown = Math.max(0, p.cooldown - dt);
      if (p.flash > 0) p.flash = Math.max(0, p.flash - dt);
      this.updatePadUi(p);
    }

    // 3. calibration state machine
    if (this.clearingLeft > 0) {
      this.clearingLeft = Math.max(0, this.clearingLeft - dt);
      if (this.clearingLeft <= 0) {
        this.stage++;
        this.initStage();
        this.pushLog('SYS', `LVL ${pad2(this.stage)} 新靶位已部署`);
      }
    } else {
      if (this.stageTime > 0) {
        this.stageTime = Math.max(0, this.stageTime - dt);
        if (this.stageTime <= 0 && !this.overtime) {
          this.overtime = true;
          this.streak = 0;
          this.pushLog('WARN', '校准超时：时间奖励清零，连击中断');
        }
      }

      if (!this.isGravLock()) this.driftPhase += dt;
      this.updateTargetPositions();

      let alignedCount = 0;
      for (let i = 0; i < this.sliders.length; i++) {
        const s = this.sliders[i];
        const ok = Math.abs(s.value - s.target) <= this.effHalf(s);
        if (ok !== s.aligned) {
          s.aligned = ok;
          s.rowEl.classList.toggle('aligned', ok);
          s.trackEl.classList.toggle('aligned', ok);
          if (ok) {
            const rect = this.rectOf(s.trackEl);
            this.spawnRipple(
              rect.left + s.value * rect.width,
              rect.top + rect.height / 2,
              '#00ff9d',
              74,
              2
            );
            soundSynth.playTick(900 + i * 90, 0.04, 0.035);
          }
        }
        if (ok) alignedCount++;
      }

      const allAligned = alignedCount === this.sliders.length;
      if (allAligned) {
        this.hold += dt;
        if (this.hold >= HOLD_NEED) this.completeStage();
      } else {
        this.hold = Math.max(0, this.hold - dt * 1.8);
      }
    }
    for (const s of this.sliders) this.syncSliderVisual(s);
    this.updateMissionUi();

    // 4. card momentum + soft viewport bounds
    for (const card of this.cards) {
      const isGrabbed = Array.from(this.grabs.values()).some(
        (g) => g.type === 'card' && g.targetId === card.id
      );
      if (!isGrabbed) {
        card.x += card.vx * dt;
        card.y += card.vy * dt;
        const damping = Math.pow(0.06, dt);
        card.vx *= damping;
        card.vy *= damping;

        const minX = this.compact ? 8 : 16;
        const maxX = Math.max(minX, this.width - card.width - minX);
        const minY = this.topBound;
        const maxY = Math.max(minY, this.height - card.height - (this.compact ? 12 : 56));

        if (card.x < minX) {
          card.x = minX;
          card.vx = Math.abs(card.vx) * 0.45;
        } else if (card.x > maxX) {
          card.x = maxX;
          card.vx = -Math.abs(card.vx) * 0.45;
        }
        if (card.y < minY) {
          card.y = minY;
          card.vy = Math.abs(card.vy) * 0.45;
        } else if (card.y > maxY) {
          card.y = maxY;
          card.vy = -Math.abs(card.vy) * 0.45;
        }
      }
      card.el.style.transform = `translate3d(${card.x.toFixed(1)}px, ${card.y.toFixed(1)}px, 0)`;
    }

    // 5. visuals
    this.updateOscilloscope(dt);
    this.renderFx(frame);
  }

  private rectOf(el: Element): DOMRect {
    let r = this.rectCache.get(el);
    if (!r) {
      r = el.getBoundingClientRect();
      this.rectCache.set(el, r);
    }
    return r;
  }

  private handleHands(frame: HandFrame): void {
    const activeHandIds = new Set<number>();
    const clearing = this.clearingLeft > 0;

    this.cursorEls.forEach((el, idx) => {
      const hand = frame.hands[idx];
      if (!hand) {
        el.style.display = 'none';
        el.classList.remove('hot', 'pinching');
        return;
      }
      activeHandIds.add(hand.id);
      const px = hand.cursor.x * this.width;
      const py = hand.cursor.y * this.height;
      el.style.display = 'block';
      el.style.transform = `translate3d(${px.toFixed(1)}px, ${py.toFixed(1)}px, 0)`;
      el.classList.toggle('pinching', hand.isPinching);
      let hot = false;

      // gesture shortcuts
      if (!clearing) {
        if (hand.gesture === 'VICTORY' && frame.timestamp - this.lastVictoryTrigger > 1200) {
          this.lastVictoryTrigger = frame.timestamp;
          const od = this.pad('overdrive');
          if (od) this.triggerPad(od, px, py);
        }
        if (hand.gesture === 'FIST' && frame.timestamp - this.lastFistTrigger > 1600) {
          this.lastFistTrigger = frame.timestamp;
          this.resetCardPositions();
          this.initStage();
          soundSynth.playModeSwitch();
          this.spawnRipple(px, py, '#ff3366', 240, 3);
          this.pushLog('FIST', `握拳手势：卡片复位，LVL ${pad2(this.stage)} 目标重掷`);
        }
        if (hand.gesture === 'POINT' && frame.timestamp - this.lastPointPulse > 420) {
          this.lastPointPulse = frame.timestamp;
          this.spawnRipple(px, py, '#ffb800', 110, 2);
        }
      }

      // continue an active grab
      const grab = this.grabs.get(hand.id);
      if (grab) {
        if (!hand.isPinching || clearing) {
          this.grabs.delete(hand.id);
          if (!clearing) soundSynth.playPinchRelease();
        } else if (grab.type === 'slider') {
          const slider = this.sliders.find((s) => s.id === grab.targetId);
          if (slider) {
            const rect = this.rectOf(slider.trackEl);
            const span = Math.max(70, rect.width * 0.9);
            slider.value = clamp01(grab.startValue + (px - grab.startPx) / span);
            slider.rowEl.classList.add('active');
            hot = true;
          }
        } else if (grab.type === 'card') {
          const card = this.cards.find((c) => c.id === grab.targetId);
          if (card && !this.isGravLock()) {
            const nextX = px - grab.offsetX;
            const nextY = py - grab.offsetY;
            card.vx = (nextX - card.x) * 14;
            card.vy = (nextY - card.y) * 14;
            card.x = nextX;
            card.y = nextY;
            card.el.classList.add('grabbed');
            hot = true;
          }
        }
        el.classList.toggle('hot', hot);
        return;
      }

      if (!clearing) {
        // Hit testing: sliders -> pads -> cards (cards top-most first)
        for (const slider of this.sliders) {
          if (inRect(px, py, this.rectOf(slider.rowEl))) {
            slider.rowEl.classList.add('hovered');
            hot = true;
            if (hand.pinchJustStarted) {
              this.grabs.set(hand.id, {
                handId: hand.id,
                type: 'slider',
                targetId: slider.id,
                offsetX: 0,
                offsetY: 0,
                startPx: px,
                startValue: slider.value,
              });
              this.interactionCount++;
              soundSynth.playPinchEngage();
              this.pushLog('SLIDE', `校准 ${slider.label}`);
            }
            break;
          }
        }

        if (!hot) {
          for (const pad of this.pads) {
            if (inRect(px, py, this.rectOf(pad.el))) {
              pad.el.classList.add('hovered');
              hot = true;
              if (hand.pinchJustStarted) this.triggerPad(pad, px, py);
              break;
            }
          }
        }

        if (!hot) {
          for (let i = this.cards.length - 1; i >= 0; i--) {
            const card = this.cards[i];
            if (inRect(px, py, this.rectOf(card.el))) {
              card.el.classList.add('hovered');
              hot = true;
              if (hand.pinchJustStarted && !this.isGravLock()) {
                this.grabs.set(hand.id, {
                  handId: hand.id,
                  type: 'card',
                  targetId: card.id,
                  offsetX: px - card.x,
                  offsetY: py - card.y,
                  startPx: px,
                  startValue: 0,
                });
                card.el.classList.add('grabbed');
                this.interactionCount++;
                soundSynth.playPinchEngage();
                this.pushLog('GRAB', `抓取全息卡片 ${card.id.toUpperCase()}`);
              }
              break;
            }
          }
        }

        if (!hot && hand.pinchJustStarted) {
          this.spawnRipple(px, py, '#00ff9d', 140, 2);
          soundSynth.playTick(760, 0.04, 0.04);
        }
      }
      el.classList.toggle('hot', hot);
    });

    for (const handId of this.grabs.keys()) {
      if (!activeHandIds.has(handId)) this.grabs.delete(handId);
    }
  }

  // ---------------------------------------------------------------------------
  // Visuals
  // ---------------------------------------------------------------------------

  private updateOscilloscope(dt: number): void {
    if (!this.wavePathA || !this.wavePathB) return;
    const energy = this.sliders[0]?.value ?? 0.6;
    const freq = this.sliders[1]?.value ?? 0.5;
    const shield = this.sliders[2]?.value ?? 0.8;
    const od = this.isOverdrive();
    const clearing = this.clearingLeft > 0;

    // average deviation from target (0 = dead centre of the band, 1 = band edge)
    let dev = 0;
    for (const s of this.sliders) {
      const d = Math.abs(s.value - s.target) / Math.max(0.01, this.effHalf(s));
      dev += d <= 1 ? d * 0.3 : 0.3 + Math.min(1, (d - 1) * 0.55) * 0.7;
    }
    dev = Math.min(1.2, dev / Math.max(1, this.sliders.length));
    const crisp = Math.max(0, 1 - dev);
    const aligned = this.sliders.length > 0 && this.sliders.every((s) => s.aligned);

    const speed = (2.4 + freq * 7.5) * (od ? 1.8 : 1) * (1 + crisp * 0.5);
    this.phase = (this.phase + dt * speed) % (Math.PI * 200);

    const ampA = (7 + energy * 22 * (0.35 + 0.65 * crisp)) * (od ? 1.15 : 1);
    const noiseAmp = 3.5 + dev * 11 + (od ? 2.5 : 0);
    const ampB = 8 + shield * 20;
    const kA = 0.035 + freq * 0.07;
    const kB = 0.03 + shield * 0.055;

    let dA = '';
    let dB = '';
    for (let x = 0; x <= 240; x += 6) {
      const win = Math.sin((x / 240) * Math.PI);
      const noise =
        (Math.sin(x * 0.41 + this.phase * 3.3) * 0.6 + Math.sin(x * 0.93 - this.phase * 5.1) * 0.4) *
        noiseAmp *
        win;
      const yA = 46 + Math.sin(x * kA + this.phase) * ampA * win + noise;
      const yB = 46 + Math.cos(x * kB - this.phase * 0.8) * ampB * win;
      dA += `${x === 0 ? 'M' : 'L'}${x} ${yA.toFixed(1)} `;
      dB += `${x === 0 ? 'M' : 'L'}${x} ${yB.toFixed(1)} `;
    }
    this.wavePathA.setAttribute('d', dA);
    this.wavePathA.setAttribute(
      'stroke',
      clearing ? '#00ff9d' : od ? '#ff3366' : aligned ? '#00ff9d' : '#00f0ff'
    );
    this.wavePathB.setAttribute('d', dB);
    this.wavePathB.setAttribute('stroke', aligned ? 'rgba(0,255,157,0.68)' : 'rgba(0,255,157,0.5)');
  }

  private pushLog(tag: string, msg: string): void {
    const now = new Date();
    const time = `${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
    this.logs.unshift({ time, msg: `[${tag}] ${msg}` });
    if (this.logs.length > 7) this.logs.pop();
    if (this.logBox) {
      this.logBox.innerHTML = this.logs
        .map((l) => `<div class="air-log-entry"><strong>${l.time}</strong>${l.msg}</div>`)
        .join('');
    }
  }

  private spawnRipple(x: number, y: number, color: string, maxRadius = 150, width = 2): void {
    this.ripples.push({ x, y, radius: 10, maxRadius, alpha: 0.9, color, width });
  }

  private renderFx(frame: HandFrame): void {
    const ctx = this.fxCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle energy links between cards
    if (this.cards.length >= 2) {
      const od = this.isOverdrive();
      ctx.save();
      ctx.strokeStyle = od ? 'rgba(255, 51, 102, 0.18)' : 'rgba(0, 240, 255, 0.12)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      for (let i = 0; i < this.cards.length - 1; i++) {
        const a = this.cards[i];
        const b = this.cards[i + 1];
        ctx.moveTo(a.x + a.width * 0.5, a.y + a.height * 0.5);
        ctx.lineTo(b.x + b.width * 0.5, b.y + b.height * 0.5);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Expanding kinetic shockwave ripples
    const dt = Math.min(Math.max(frame.dt, 0), 0.05);
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const r = this.ripples[i];
      r.radius += (r.maxRadius - r.radius) * Math.min(1, dt * 7.5) + 32 * dt;
      r.alpha -= dt * 1.45;
      if (r.alpha <= 0.02 || r.radius >= r.maxRadius) {
        this.ripples.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.strokeStyle = r.color;
      ctx.globalAlpha = Math.max(0, r.alpha);
      ctx.lineWidth = r.width;
      ctx.beginPath();
      ctx.arc(r.x, r.y, r.radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  public resize(width: number, height: number): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    if (this.fxCanvas && this.fxCtx) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.fxCanvas.width = Math.round(this.width * dpr);
      this.fxCanvas.height = Math.round(this.height * dpr);
      this.fxCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    const nextCompact = this.width <= 860;
    const nextFour = nextCompact && this.width >= 700 && this.height <= 520;
    const modeChanged = this.layoutReady && (nextCompact !== this.compact || nextFour !== this.fourCol);
    this.relayoutCards(!this.layoutReady || modeChanged);
  }

  public unmount(): void {
    this.root?.remove();
    this.root = null;
    this.fxCanvas = null;
    this.fxCtx = null;
    this.missionEl = null;
    this.elStage = null;
    this.elTimer = null;
    this.elScore = null;
    this.elHint = null;
    this.missionFill = null;
    this.reactorCard = null;
    this.grabs.clear();
    this.rectCache.clear();
  }

  public getGuide(): GestureGuideItem[] {
    return [
      { gesture: '捏合', action: '拖动滑块对准橙色靶区，三路齐平并保持稳定即完成校准' },
      { gesture: '剪刀手', action: '触发超频模式：得分翻倍，但靶区收窄、时间更紧' },
      { gesture: '握拳', action: '复位全息卡片，并重掷当前关卡的目标靶位' },
      { gesture: '食指', action: '发射扫描波纹标记当前指向位置' },
    ];
  }

  public getTelemetry(): TelemetryItem[] {
    const od = this.pad('overdrive');
    const gv = this.pad('gravlock');
    let buff = 'STANDBY';
    if (od && od.activeLeft > 0) buff = `OVERDRIVE ${od.activeLeft.toFixed(1)}s`;
    else if (gv && gv.activeLeft > 0) buff = `GRAV LOCK ${gv.activeLeft.toFixed(1)}s`;
    return [
      { label: '校准关卡', value: `LVL ${pad2(this.stage)}` },
      { label: '当前得分', value: `${this.score} ×${this.formatMult(this.scoreMultiplier())}` },
      { label: '最高纪录', value: String(this.best) },
      { label: '增益状态', value: buff },
      { label: '连击', value: String(this.streak) },
      { label: '交互计数', value: String(this.interactionCount) },
    ];
  }
}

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
  rowEl: HTMLElement;
  trackEl: HTMLElement;
  fillEl: HTMLElement;
  valEl: HTMLElement;
}

interface PadControl {
  id: string;
  label: string;
  el: HTMLElement;
  active: boolean;
}

interface Ripple {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  alpha: number;
  color: string;
}

interface GrabState {
  handId: number;
  type: 'card' | 'slider';
  targetId: string;
  offsetX: number;
  offsetY: number;
}

export class AirCursorModule implements ExperimentModule {
  public readonly id = 'air-ui';
  public readonly code = 'MOD-01';
  public readonly title = '隔空操控台';
  public readonly subtitle = 'SPATIAL AIR UI';

  private root: HTMLElement | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;
  private wavePathA: SVGPathElement | null = null;
  private wavePathB: SVGPathElement | null = null;
  private logBox: HTMLElement | null = null;
  private cursorEls: HTMLElement[] = [];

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

  private phase = 0;
  private interactionCount = 0;
  private overdrive = false;
  private gravLock = false;
  private lastVictoryTrigger = 0;
  private lastFistTrigger = 0;
  private lastPointPulse = 0;

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth;
    this.height = container.clientHeight || window.innerHeight;
    this.cards = [];
    this.sliders = [];
    this.pads = [];
    this.grabs.clear();
    this.ripples = [];

    const stage = document.createElement('div');
    stage.className = 'air-stage';
    this.root = stage;

    // Background kinetic FX canvas
    const fxCanvas = document.createElement('canvas');
    fxCanvas.className = 'air-fx-canvas';
    stage.appendChild(fxCanvas);
    this.fxCanvas = fxCanvas;
    this.fxCtx = fxCanvas.getContext('2d');

    // Balanced starting layout is computed in relayoutCards() once cards exist.
    const col1 = 0;
    const col2 = 0;
    const row1 = 0;
    const row2 = 0;

    // Card 1: Core Reactor Sliders
    const reactorCard = this.createCard('reactor', 'REACTOR // TUNER', 'PINCH SLIDERS', col1, row1);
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
      row.innerHTML = `
        <div class="air-slider-meta">
          <span>${def.label}</span>
          <span class="s-val"></span>
        </div>
        <div class="air-slider-track"><div class="air-slider-fill"></div></div>
      `;
      const trackEl = row.querySelector('.air-slider-track') as HTMLElement;
      const fillEl = row.querySelector('.air-slider-fill') as HTMLElement;
      const valEl = row.querySelector('.s-val') as HTMLElement;
      const ctrl: SliderControl = {
        id: def.id,
        label: def.label,
        unit: def.unit,
        value: def.initial,
        rowEl: row,
        trackEl,
        fillEl,
        valEl,
      };
      this.syncSliderVisual(ctrl);
      this.sliders.push(ctrl);
      sliderWrap.appendChild(row);
    }
    reactorCard.el.appendChild(sliderWrap);

    // Card 2: Neural Oscilloscope
    const waveCard = this.createCard('scope', 'NEURAL // SCOPE', 'LIVE SIGNAL', col2, row1);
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

    // Card 3: Tactical Toggle Matrix
    const padCard = this.createCard('matrix', 'TACTICAL // PADS', 'PINCH TOGGLE', col1, row2);
    const padGrid = document.createElement('div');
    padGrid.className = 'air-toggle-grid';
    const padDefs = [
      { id: 'overdrive', label: '超频模式' },
      { id: 'gravlock', label: '引力锁定' },
      { id: 'sonar', label: '声呐脉冲' },
      { id: 'reset', label: '复位阵列' },
    ];
    for (const def of padDefs) {
      const padEl = document.createElement('div');
      padEl.className = 'air-pad';
      padEl.textContent = def.label;
      padGrid.appendChild(padEl);
      this.pads.push({ id: def.id, label: def.label, el: padEl, active: false });
    }
    padCard.el.appendChild(padGrid);

    // Card 4: Diagnostic Feed
    const logCard = this.createCard('logs', 'EVENT // STREAM', 'DRAG CARD', col2, row2);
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
    this.pushLog('SYS', '隔空操控台已上线，捏合滑块或面板即可操控');
  }

  private getTopInset(): number {
    const raw = getComputedStyle(document.documentElement).getPropertyValue('--hud-top-offset');
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
    return this.compact ? 132 : 68;
  }

  /**
   * Places the four holographic cards for the current viewport:
   * - desktop: original two-column layout with the left telemetry gutter
   * - phone portrait: compact 2x2 grid
   * - phone landscape: single row of four cards
   */
  private relayoutCards(reset: boolean): void {
    if (this.cards.length === 0) return;
    const compact = this.width <= 860;
    const fourCol = compact && this.width >= 700 && this.height <= 520;
    const gap = 8;
    const positions: Record<string, { x: number; y: number }> = {};
    let cardW = 264;
    let topBound = 74;

    if (compact) {
      const margin = 8;
      const top = this.getTopInset() + 6;
      topBound = top;
      if (fourCol) {
        cardW = Math.floor((this.width - margin * 2 - gap * 3) / 4);
        this.cards.forEach((c, i) => {
          positions[c.id] = { x: margin + i * (cardW + gap), y: top };
        });
      } else {
        cardW = Math.floor((this.width - margin * 2 - gap) / 2);
        for (const c of this.cards) c.el.style.width = `${cardW}px`;
        const hOf = (id: string): number => {
          const c = this.cards.find((x) => x.id === id);
          return c ? c.el.offsetHeight || c.height : 150;
        };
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
      const row2 = Math.min(this.height - 235, 362);
      positions.reactor = { x: col1, y: row1 };
      positions.scope = { x: col2, y: row1 };
      positions.matrix = { x: col1, y: row2 };
      positions.logs = { x: col2, y: row2 };
    }

    this.compact = compact;
    this.fourCol = fourCol;
    this.topBound = topBound;

    for (const c of this.cards) {
      c.el.style.width = `${cardW}px`;
      c.width = cardW;
      const h = c.el.offsetHeight;
      if (h > 0) c.height = h;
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

  private syncSliderVisual(slider: SliderControl): void {
    const pct = Math.round(slider.value * 100);
    slider.fillEl.style.width = `${pct}%`;
    if (slider.id === 'energy') {
      slider.valEl.textContent = `${(slider.value * 9.8).toFixed(1)} ${slider.unit}`;
    } else if (slider.id === 'freq') {
      slider.valEl.textContent = `${Math.round(20 + slider.value * 180)} ${slider.unit}`;
    } else {
      slider.valEl.textContent = `${pct}${slider.unit}`;
    }
  }

  private pushLog(tag: string, msg: string): void {
    const now = new Date();
    const time = `${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
    this.logs.unshift({ time, msg: `[${tag}] ${msg}` });
    if (this.logs.length > 7) this.logs.pop();
    if (this.logBox) {
      this.logBox.innerHTML = this.logs
        .map((l) => `<div class="air-log-entry"><strong>${l.time}</strong>${l.msg}</div>`)
        .join('');
    }
  }

  private spawnRipple(x: number, y: number, color: string, maxRadius = 150): void {
    this.ripples.push({ x, y, radius: 10, maxRadius, alpha: 0.9, color });
  }

  private triggerPad(pad: PadControl, px: number, py: number): void {
    this.interactionCount++;
    if (pad.id === 'overdrive') {
      this.overdrive = !this.overdrive;
      pad.active = this.overdrive;
      pad.el.classList.toggle('on', pad.active);
      soundSynth.playPulse();
      this.spawnRipple(px, py, this.overdrive ? '#ff3366' : '#00f0ff', 220);
      this.pushLog('PAD', this.overdrive ? '超频模式已激活' : '超频模式已关闭');
    } else if (pad.id === 'gravlock') {
      this.gravLock = !this.gravLock;
      pad.active = this.gravLock;
      pad.el.classList.toggle('on', pad.active);
      soundSynth.playPinchEngage();
      this.spawnRipple(px, py, '#00ff9d', 180);
      this.pushLog('PAD', this.gravLock ? '面板引力锁定已开启' : '面板自由拖拽已恢复');
    } else if (pad.id === 'sonar') {
      soundSynth.playPulse();
      this.spawnRipple(this.width * 0.56, this.height * 0.5, '#00f0ff', Math.max(this.width, this.height) * 0.55);
      this.pushLog('SONAR', '全向空间声呐脉冲已发射');
    } else if (pad.id === 'reset') {
      this.resetCardPositions();
      soundSynth.playModeSwitch();
      this.spawnRipple(px, py, '#ffb800', 200);
      this.pushLog('SYS', '全部全息面板已复位');
    }
  }

  private resetCardPositions(): void {
    for (const c of this.cards) {
      c.x = c.homeX;
      c.y = c.homeY;
      c.vx = 0;
      c.vy = 0;
    }
  }

  public update(frame: HandFrame): void {
    if (!this.root) return;

    // Clear per-frame hover states
    this.cards.forEach((c) => c.el.classList.remove('hovered', 'grabbed'));
    this.sliders.forEach((s) => s.rowEl.classList.remove('hovered', 'active'));
    this.pads.forEach((p) => p.el.classList.remove('hovered'));

    const activeHandIds = new Set<number>();

    // Update air cursors and handle hand interactions
    this.cursorEls.forEach((el, idx) => {
      const hand = frame.hands[idx];
      if (!hand) {
        el.style.display = 'none';
        return;
      }
      activeHandIds.add(hand.id);
      const px = hand.cursor.x * this.width;
      const py = hand.cursor.y * this.height;
      el.style.display = 'block';
      el.style.transform = `translate3d(${px}px, ${py}px, 0)`;
      el.classList.toggle('pinching', hand.isPinching);

      // Gesture shortcuts
      if (hand.gesture === 'VICTORY' && frame.timestamp - this.lastVictoryTrigger > 1200) {
        this.lastVictoryTrigger = frame.timestamp;
        const overdrivePad = this.pads.find((p) => p.id === 'overdrive');
        if (overdrivePad) this.triggerPad(overdrivePad, px, py);
      }

      if (hand.gesture === 'FIST' && frame.timestamp - this.lastFistTrigger > 1400) {
        this.lastFistTrigger = frame.timestamp;
        this.resetCardPositions();
        soundSynth.playModeSwitch();
        this.spawnRipple(px, py, '#ff3366', 240);
        this.pushLog('FIST', '握拳手势触发：空间面板复位');
      }

      if (hand.gesture === 'POINT' && frame.timestamp - this.lastPointPulse > 420) {
        this.lastPointPulse = frame.timestamp;
        this.spawnRipple(px, py, '#ffb800', 110);
      }

      // Active grab continuation
      const grab = this.grabs.get(hand.id);
      if (grab) {
        if (!hand.isPinching) {
          this.grabs.delete(hand.id);
          soundSynth.playPinchRelease();
        } else if (grab.type === 'slider') {
          const slider = this.sliders.find((s) => s.id === grab.targetId);
          if (slider) {
            const rect = slider.trackEl.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (px - rect.left) / Math.max(1, rect.width)));
            slider.value = ratio;
            slider.rowEl.classList.add('active');
            this.syncSliderVisual(slider);
          }
        } else if (grab.type === 'card') {
          const card = this.cards.find((c) => c.id === grab.targetId);
          if (card && !this.gravLock) {
            const nextX = px - grab.offsetX;
            const nextY = py - grab.offsetY;
            card.vx = (nextX - card.x) * 14;
            card.vy = (nextY - card.y) * 14;
            card.x = nextX;
            card.y = nextY;
            card.el.classList.add('grabbed');
          }
        }
        return;
      }

      // Hit testing: Sliders -> Pads -> Cards
      let hitSomething = false;
      for (const slider of this.sliders) {
        const rect = slider.rowEl.getBoundingClientRect();
        if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
          slider.rowEl.classList.add('hovered');
          hitSomething = true;
          if (hand.pinchJustStarted) {
            this.grabs.set(hand.id, {
              handId: hand.id,
              type: 'slider',
              targetId: slider.id,
              offsetX: 0,
              offsetY: 0,
            });
            this.interactionCount++;
            soundSynth.playPinchEngage();
            this.pushLog('SLIDE', `调节 ${slider.label}`);
          }
          break;
        }
      }

      if (!hitSomething) {
        for (const pad of this.pads) {
          const rect = pad.el.getBoundingClientRect();
          if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
            pad.el.classList.add('hovered');
            hitSomething = true;
            if (hand.pinchJustStarted) {
              this.triggerPad(pad, px, py);
            }
            break;
          }
        }
      }

      if (!hitSomething) {
        // Iterate from top-most to bottom-most card
        for (let i = this.cards.length - 1; i >= 0; i--) {
          const card = this.cards[i];
          const rect = card.el.getBoundingClientRect();
          if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
            card.el.classList.add('hovered');
            hitSomething = true;
            if (hand.pinchJustStarted && !this.gravLock) {
              this.grabs.set(hand.id, {
                handId: hand.id,
                type: 'card',
                targetId: card.id,
                offsetX: px - card.x,
                offsetY: py - card.y,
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

      if (!hitSomething && hand.pinchJustStarted) {
        this.spawnRipple(px, py, '#00ff9d', 140);
        soundSynth.playTick(760, 0.04, 0.04);
      }
    });

    // Clean up grabs for vanished hands
    for (const handId of this.grabs.keys()) {
      if (!activeHandIds.has(handId)) {
        this.grabs.delete(handId);
      }
    }

    // Apply momentum physics & soft viewport bounds to ungrabbed cards
    const dt = frame.dt;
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

    // Update live waveform oscilloscope
    this.updateOscilloscope(dt);

    // Render ripples & tether lines on FX canvas
    this.renderFx(frame);
  }

  private updateOscilloscope(dt: number): void {
    if (!this.wavePathA || !this.wavePathB) return;
    const energy = this.sliders[0]?.value ?? 0.6;
    const freq = this.sliders[1]?.value ?? 0.5;
    const shield = this.sliders[2]?.value ?? 0.8;

    const speed = (2.4 + freq * 7.5) * (this.overdrive ? 1.8 : 1);
    this.phase += dt * speed;

    const ampA = (10 + energy * 28) * (this.overdrive ? 1.2 : 1);
    const ampB = 8 + shield * 22;
    const kA = 0.04 + freq * 0.08;
    const kB = 0.03 + shield * 0.06;

    let dA = '';
    let dB = '';
    for (let x = 0; x <= 240; x += 6) {
      const yA = 46 + Math.sin(x * kA + this.phase) * ampA * Math.sin((x / 240) * Math.PI);
      const yB = 46 + Math.cos(x * kB - this.phase * 0.8) * ampB * Math.sin((x / 240) * Math.PI);
      dA += `${x === 0 ? 'M' : 'L'}${x} ${yA.toFixed(1)} `;
      dB += `${x === 0 ? 'M' : 'L'}${x} ${yB.toFixed(1)} `;
    }
    this.wavePathA.setAttribute('d', dA);
    this.wavePathA.setAttribute('stroke', this.overdrive ? '#ff3366' : '#00f0ff');
    this.wavePathB.setAttribute('d', dB);
  }

  private renderFx(frame: HandFrame): void {
    const ctx = this.fxCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle energy links between cards
    if (this.cards.length >= 2) {
      ctx.save();
      ctx.strokeStyle = this.overdrive ? 'rgba(255, 51, 102, 0.16)' : 'rgba(0, 240, 255, 0.12)';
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
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const r = this.ripples[i];
      r.radius += (r.maxRadius - r.radius) * Math.min(1, frame.dt * 7.5) + 32 * frame.dt;
      r.alpha -= frame.dt * 1.45;
      if (r.alpha <= 0.02 || r.radius >= r.maxRadius) {
        this.ripples.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.strokeStyle = r.color;
      ctx.globalAlpha = Math.max(0, r.alpha);
      ctx.lineWidth = 2;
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
    this.grabs.clear();
  }

  public getGuide(): GestureGuideItem[] {
    return [
      { gesture: '捏合', action: '拖动滑块、按压战术开关或抓取全息卡片' },
      { gesture: '食指', action: '隔空指向并释放高频动能波纹' },
      { gesture: '剪刀手', action: '一键切换反应堆超频模式' },
      { gesture: '握拳', action: '将所有浮动卡片一键复位至初始阵列' },
    ];
  }

  public getTelemetry(): TelemetryItem[] {
    return [
      { label: '反应堆状态', value: this.overdrive ? 'OVERDRIVE' : 'NOMINAL' },
      { label: '引力锁', value: this.gravLock ? 'LOCKED' : 'FREE' },
      { label: '当前抓取', value: `${this.grabs.size} OBJ` },
      { label: '交互计数', value: String(this.interactionCount) },
    ];
  }
}

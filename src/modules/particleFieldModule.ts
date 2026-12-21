import * as THREE from 'three';
import { GestureEdgeLatch, advanceHold, idleHold, type GesturePose, type HoldState } from '../core/gestureActions';
import { DuetControl } from '../core/duetControl';
import { clamp } from '../core/handGeometry';
import type { PalmAnchor } from '../core/palmField';
import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, StageNotice, TelemetryItem, TrackedHand, Vec2 } from '../types/hand';
import { renderPalm } from '../core/palmField';

interface Formation { id: string; label: string; hint: string }
const FORMATIONS: Formation[] = [
  { id: 'galaxy', label: '星云旋臂', hint: '舒展的轨道' },
  { id: 'torus', label: '拓扑流环', hint: '闭合的环流' },
  { id: 'helix', label: '双螺旋', hint: '两股彩色链' },
  { id: 'lattice', label: '晶格方阵', hint: '排列成阵列' },
];
const COUNT = 2300;
interface Pull { strength: number; id: number; startedAt: number; release: boolean }
interface Burst { at: number; x: number; y: number; strength: number }
interface Link { from: Vec2; to: Vec2; energy: number; span: number; startSpan: number; result: string }

/**
 * A spring-released particle field. Particles have identity, colour by anatomical/topological groups,
 * and physical state. A hold can collect or expand it; only a held pair crosses the two palms.
 */
export class ParticleFieldModule implements ExperimentModule {
  public readonly id = 'particles-3d';
  public readonly code = 'MOD-02';
  public readonly title = '量子星尘';
  public readonly subtitle = 'QUANTUM STARDUST';
  private root: HTMLElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private points: THREE.Points | null = null;
  private dots: THREE.Points | null = null;
  private glowTex: THREE.CanvasTexture | null = null;
  private fxCanvas: HTMLCanvasElement | null = null;
  private fxCtx: CanvasRenderingContext2D | null = null;
  private dockButtons: HTMLButtonElement[] = [];
  private goalEl: HTMLElement | null = null;
  private width = 1280;
  private height = 720;
  private pos = new Float32Array(COUNT * 3);
  private vel = new Float32Array(COUNT * 3);
  private colors = new Float32Array(COUNT * 3);
  private targetColors = new Float32Array(COUNT * 3);
  private base = new Float32Array(COUNT * 3);
  private group = new Float32Array(COUNT * 3);
  private seeds = new Float32Array(COUNT * 3);
  private baseGoal = new Float32Array(COUNT * 3);
  private formation = 0;
  private morphAt = -Infinity;
  private morphUntil = -Infinity;
  private screenScale = 1;
  private rotX = 0.22;
  private rotY = 0.34;
  private reduced = false;
  private foreground = false;
  private drawPos = new Float32Array(COUNT * 3);
  private state = 'AUTO ORBIT';
  private charge = 0;
  private chargeId = -1;
  private pulse: Pull | null = null;
  private burst: Burst | null = null;
  private result: Link | null = null;
  private held = new Map<number, { latest: TrackedHand; seenAt: number; pinch: HoldState; edges: GestureEdgeLatch; effect: string; char: 'idle' | 'active'; started: boolean; swipeAt: number; baseX: number; baseY: number }>();
  private drawPads: Array<PalmAnchor & { lid: number }> = [];
  private pair = new DuetControl({ minSpan: 0.23, maxSpan: 0.74, relative: false, allow: (a, b) => Math.abs(a[0].y - b[0].y) < 0.29 });
  private instruction = '捏合抓旋 · 握拳蓄力后松开 · 双掌相对保持可成形星桥。';
  private pairLast: { a: Vec2; b: Vec2 } | null = null;
  private formationLine(): string { return `形态：${FORMATIONS[this.formation].label}`; }
  private guideLine(): string {
    const state = this.pair.current.state;
    if (state === 'ready') return '双掌相对对齐，再保持片刻建立约束力场。';
    if (state === 'engaged') {
      if (!this.result?.energy) return '保持两掌连接：星尘汇成一条流动的光带。';
      const tension = (this.result.energy - .49) / .42;
      return tension >= 1 ? '满格星桥已成形。分开双掌，看它释放。' : `星桥已成。先将通路拉紧至满格，再分开双掌（${Math.round(clamp(tension, 0, 1) * 100)}%）。`;
    }
    if (state === 'released' && this.result?.result) return `${this.result.result}已成形。轨迹短暂停留，你还可以继续抓旋。`;
    if (this.chargeId >= 0 && this.charge > 0) return `已蓄能 ${Math.round(this.charge * 100)}%。张开手掌，冲击会向它所在的位置扩散。`;
    if (this.result?.energy) return '上一轮星桥的余波仍在。再握拳或重新对齐双掌，可继续探索。';
    return '捏合抓旋；握拳蓄力，换掌式松开冲击；双掌相对保持，再开合星桥。';
  }
  private linkPlan = false;
  private linkStart = 0;
  private lastNow = 0;
  private pendingRelease: { strength: number; at: number; x: number; y: number; id: number } | null = null;
  private lastVictory = 0;
  private notice: StageNotice | null = null;
  private anchorPos = new THREE.Vector3();
  private motionScale = 1;
  private resultSpanningAt = -Infinity;

  public mount(container: HTMLElement): void {
    this.width = container.clientWidth || window.innerWidth; this.height = container.clientHeight || window.innerHeight;
    const stage = document.createElement('div'); stage.className = 'particle-stage'; this.root = stage;
    stage.innerHTML = `<canvas class="air-fx-canvas" aria-hidden="true"></canvas><section class="particle-brief" data-hud-control="true"><span class="eyebrow">MODULE 02 / FORCE FIELD</span><h1>把星尘，握成一个瞬间。</h1><p class="particle-guide"></p><div class="force-readout"><span>力场 <b class="force-value">FREE</b></span><span>核心 <b class="charge-value">0%</b></span></div><div class="charge-track"><div class="charge-fill"></div></div></section>`;
    const fx = stage.querySelector<HTMLCanvasElement>('.air-fx-canvas')!; this.fxCanvas = fx; this.fxCtx = fx.getContext('2d');
    this.goalEl = stage.querySelector('.particle-guide');
    const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25)); renderer.setSize(this.width, this.height); renderer.setClearColor(0, 0);
    renderer.domElement.classList.add('particle-canvas'); renderer.domElement.setAttribute('aria-label', '手势驱动的三维粒子场');
    stage.insertBefore(renderer.domElement, fx); this.renderer = renderer;
    const scene = new THREE.Scene(); this.scene = scene; this.camera = new THREE.PerspectiveCamera(46, this.width / Math.max(1, this.height), 0.1, 100); this.camera.position.set(0, 0.05, 10.8);
    this.resetParticles();
    const geom = new THREE.BufferGeometry(); geom.setAttribute('position', new THREE.BufferAttribute(this.drawPos, 3)); geom.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));
    this.glowTex = this.glowTexture(); const dustMat = new THREE.PointsMaterial({ size: 0.108, map: this.glowTex, vertexColors: true, transparent: true, opacity: 0.86, depthWrite: false, blending: THREE.AdditiveBlending });
    this.points = new THREE.Points(geom, dustMat); scene.add(this.points);
    const nodeGeo = new THREE.BufferGeometry(); nodeGeo.setAttribute('position', new THREE.BufferAttribute(this.base, 3));
    this.dots = new THREE.Points(nodeGeo, new THREE.PointsMaterial({ color: 0xacf7ff, size: 0.030, transparent: true, opacity: 0.34, depthWrite: false, blending: THREE.AdditiveBlending })); scene.add(this.dots);
    // The dock is secondary to the scene; all controls are still available by keyboard and touch.
    const dock = document.createElement('div'); dock.className = 'particle-dock'; dock.dataset.hudControl = 'true';
    dock.innerHTML = `<span class="eyebrow">FIELD // ARCHIVE</span>`; const grp = document.createElement('div'); grp.className = 'dock-btn-group';
    this.dockButtons = FORMATIONS.map((f, i) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'dock-btn'; b.dataset.formation = f.id; b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => this.selectFormation(i, '终端点击')); const n = document.createElement('span'); n.textContent = `0${i + 1}`; const text = document.createElement('span'); text.textContent = f.label; b.append(n, text); grp.appendChild(b); return b; }); dock.appendChild(grp); stage.appendChild(dock);
    container.appendChild(stage);
    this.paintDock(); this.resize(this.width, this.height);
  }
  private resetParticles(): void {
    this.held.clear(); this.pair.reset(); this.pairLast = null; this.linkPlan = false; this.result = null; this.charge = 0; this.chargeId = -1; this.pulse = null; this.pendingRelease = null; this.burst = null;
    this.screenScale = 1;
    this.formation = 0; this.morphAt = -Infinity;
    for (let i = 0; i < COUNT; i++) {
      this.seeds[i * 3] = Math.random() * Math.PI * 2; this.seeds[i * 3 + 1] = Math.random() * 2 - 1; this.seeds[i * 3 + 2] = 0.5 + Math.random() * 0.5;
    }
    this.applyFormation(true);
    this.pos.set(this.base); this.vel.fill(0); this.colors.set(this.targetColors); this.drawPos.set(this.base);
  }
  private glowTexture(): THREE.CanvasTexture {
    const c = document.createElement('canvas'); c.width = c.height = 48; const ctx = c.getContext('2d')!;
    const g = ctx.createRadialGradient(24, 24, 0, 24, 24, 24); g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.22, 'rgba(166,247,255,.80)'); g.addColorStop(0.52, 'rgba(61,202,255,.17)'); g.addColorStop(1, 'rgba(0,80,170,0)'); ctx.fillStyle = g; ctx.fillRect(0, 0, 48, 48);
    const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; return tex;
  }
  private applyFormation(atStart = false): void {
    // Each source group maps to a visible region in the target; the particles only change colour slowly.
    const id = FORMATIONS[this.formation].id; const c = new THREE.Color();
    for (let i = 0; i < COUNT; i++) {
      const t = i / COUNT, i3 = i * 3; const j = this.seeds[i3] * 997; const uniform = Math.sin(j * 12.9898) * .5 + .5;
      let x = 0, y = 0, z = 0, group = i % 3, hue = 0.52;
      if (id === 'galaxy') {
        const arm = i % 3, radius = Math.pow(t, 0.67) * 4.8; const a = arm * Math.PI * 2 / 3 + radius * 1.13 + this.seeds[i3 + 1] * 0.19;
        x = Math.cos(a) * radius; z = Math.sin(a) * radius; y = this.seeds[i3 + 1] * (0.26 - t * 0.19);
        hue = group === 0 ? 0.49 : group === 1 ? 0.69 : 0.55;
      } else if (id === 'torus') {
        const band = i % 12, a = (band / 12 + t / 12) * Math.PI * 2, b = Math.fround(j) * 1.39 + t * 23; const R = 3.48 + Math.cos(b) * 0.32 + this.seeds[i3 + 1] * 0.075, r = 0.71 + this.seeds[i3 + 1] * .12;
        x = (R + Math.cos(a) * r) * Math.cos(b); y = Math.sin(a) * r * 1.2 + this.seeds[i3 + 1] * .07; z = (R + Math.cos(a) * r) * Math.sin(b);
        hue = group === 0 ? 0.49 : group === 1 ? 0.59 : 0.72;
      } else if (id === 'helix') {
        const strand = i % 2, height = (t - 0.5) * 6.6, a = height * 1.61 + strand * Math.PI + this.seeds[i3 + 1] * .11; const radial = 1.76 + (this.seeds[i3 + 2] - .8) * .48; group = strand;
        x = Math.cos(a) * radial; y = height + this.seeds[i3 + 1] * 0.06; z = Math.sin(a) * radial;
        hue = strand === 0 ? .51 : .91;
      } else {
        const size = 16, ix = i % size, iz = Math.floor(i / size) % size, iy = Math.floor(i / (size * size));
        const dx = (ix - 7.5) * .365, dy = (iy - 4.5) * .463, dz = (iz - 7.5) * .365;
        // A rotated lattice has visible depth instead of the square silhouette of a cube.
        const ang = .47;
        x = dx * Math.cos(ang) - dy * Math.sin(ang); y = dx * Math.sin(ang) + dy * Math.cos(ang); z = dz;
        group = (ix + iy + iz) % 3;
        hue = group === 0 ? .045 : group === 1 ? .49 : .58;
      }
      this.base[i3] = x; this.base[i3 + 1] = y; this.base[i3 + 2] = z; this.group[i3] = group;
      // Subtle hue differences within groups, always visible as positive additive colours.
      c.setHSL(hue, group === 2 && id === 'galaxy' ? 0.70 : 0.88, 0.54 + uniform * 0.115);
      this.targetColors[i3] = c.r; this.targetColors[i3 + 1] = c.g; this.targetColors[i3 + 2] = c.b;
      if (atStart) { this.baseGoal[i3] = x; this.baseGoal[i3 + 1] = y; this.baseGoal[i3 + 2] = z; }
    }
  }
  private paintDock(): void {
    this.dockButtons.forEach((b, i) => { const on = i === this.formation; b.classList.toggle('active', on); b.setAttribute('aria-pressed', String(on)); });
  }
  private selectFormation(index: number, origin = '', pan = 0): void {
    const next = (index + FORMATIONS.length) % FORMATIONS.length; if (next === this.formation) return;
    this.formation = next;
    for (let i = 0; i < COUNT; i++) { this.baseGoal[i * 3] = this.base[i * 3]; this.baseGoal[i * 3 + 1] = this.base[i * 3 + 1]; this.baseGoal[i * 3 + 2] = this.base[i * 3 + 2]; }
    this.applyFormation();
    if (this.morphAt < this.lastNow - 200) this.morphAt = this.lastNow;
    this.morphUntil = this.lastNow + 920;
    for (let i = 0; i < COUNT; i++) { const i3 = i * 3; this.vel[i3] += (Math.random() - .5) * 0.16; this.vel[i3 + 1] += .09; this.vel[i3 + 2] += (Math.random() - .5) * .16; }
    this.paintDock(); if (origin) soundSynth.playModeSwitch(pan, 'formation'); this.snapState = `${this.snapState} 形态：${FORMATIONS[next].label}`;
  }
  private snapState = '静态坐标：将手掌放进取景；保持捏合旋转。合掌间隔对齐可形成约束通路。';
  private pointer(hand: TrackedHand): THREE.Vector3 {
    const v = new THREE.Vector3((hand.palmCenter.x - .5) * 8.9, -(hand.palmCenter.y - .5) * 7.7 + .32, 0.5); return v;
  }
  private updateForce(hand: TrackedHand, now: number): void {
    const h = this.held.get(hand.trackingId); if (!h) return;
    const isFist = hand.gesture === 'FIST', isPinch = hand.isPinching && !h.pinch.cancelled && !this.linkPlan;
    if (isFist && !h.started) { h.started = true; h.baseX = hand.cursor.x; h.baseY = hand.cursor.y; this.chargeId = hand.trackingId; }
    if (isFist) {
      if (this.chargeId === hand.trackingId) this.charge = Math.min(1, this.charge + Math.min(0.045, hand.isPinching ? 0.01 : 0.020));
      this.state = `蓄力 ${Math.round(this.charge * 100)}%`;
      h.effect = '持续握拳蓄能 · 松开生成冲击';
    } else {
      if (this.pulse) { /* a release shockwave remains visible until its energy is spent */ }
      if (h.started) {
        h.started = false;
        const dx = hand.cursor.x - h.baseX, dy = hand.cursor.y - h.baseY;
        // A swipe OR a held charge produces a useful release. Fast fist->palm at rest is only a simple pulse.
        const strength = clamp(0.28 + this.charge * 0.72 + Math.hypot(dx, dy) * 1.45, 0.28, 1);
        if (this.chargeId === hand.trackingId) this.charge = 0;
        this.pendingRelease = { strength, at: now, x: clamp((hand.palmCenter.x - .5) * 8.9, -4.0, 4.0), y: -(hand.palmCenter.y - .5) * 7.7 + .32, id: hand.trackingId };
        h.effect = `蓄力 ${Math.round(strength * 100)}% · 松手释放`;
      }
    }
    if (isPinch) {
      const g = isFist && h.started ? 1 : -1;
      const cur = this.pointer(hand), ax = cur.x - this.anchorPos.x, ay = cur.y - this.anchorPos.y;
      this.rotY += ax * 1.55 * g; this.rotX += ay * 1.33 * g;
      h.effect = '抓旋 · 松手保留惯性'; this.state = 'PINCH ORBIT';
    } else if (hand.gesture === 'OPEN_PALM' && !this.linkPlan) {
      if (hand.palmVelocity.x > 0.52 && now - h.swipeAt > 550) {
        // The two-sided trailing wake only hits particles near the actual sweep, not the whole field.
        h.swipeAt = now; const dir = Math.sign(hand.palmVelocity.x); const curl = this.pointer(hand); this.anchorPos.copy(curl); this.burst = { at: now, x: curl.x - dir * .33, y: curl.y, strength: 0.62 };
        soundSynth.tone(365, 0.17, 0.030, clamp(hand.cursor.x * 2 - 1, -1, 1), 'sine', 650, 'swipe');
        h.effect = '扇动星尘 · 波峰沿挥动方向扩散';
      }
    }
  }
  private applyDuet(frame: HandFrame): void {
    const open = frame.hands.filter(h => h.gesture === 'OPEN_PALM' && h.isPinching === false && !this.held.get(h.trackingId)?.started);
    let a: TrackedHand | null = null, b: TrackedHand | null = null;
    if (open.length === 2 && frame.hands.length === 2) [a, b] = open[0].cursor.x < open[1].cursor.x ? [open[0], open[1]] : [open[1], open[0]];
    const prior = this.pair.current.state;
    const independent = [...this.held.values()].some(h => h.seenAt === frame.timestamp && (h.pinch.active || h.started));
    const step = this.pair.update(a?.landmarks ?? null, b?.landmarks ?? null, frame.timestamp, independent);
    const now = this.pair.current.state;
    if (now === 'ready' || now === 'engaged') {
      const pa = this.pair.current.a, pb = this.pair.current.b;
      this.linkPlan = true; this.linkStart = now === 'engaged' && prior !== 'engaged' ? frame.timestamp : this.linkStart;
      if (now === 'engaged') {
        const span = this.pair.current.progress, target = clamp(0.68 + span * 0.83, .48, 2.25);
        this.state = 'CONSTRAINED FIELD';
        if (!this.result || this.result.energy < .35) this.result = { from: pa, to: pb, energy: this.charge, span, startSpan: this.screenScale / target * span, result: '未形成放电' };
        const connected = Math.max(0, Math.min(1, (frame.timestamp - this.linkStart) / 380));
        this.charge = Math.max(this.charge, connected); // holding steady charges the link; widening releases that energy
        this.screenScale += (target - this.screenScale) * (1 - Math.exp(-frame.dt * 6));
        this.burst = null;
      }
      this.pairLast = { a: { x: pa.x * this.width, y: pa.y * this.height }, b: { x: pb.x * this.width, y: pb.y * this.height } };
      return;
    }
    if (prior === 'engaged' && (step?.state === 'released' || step?.state === 'cancelled')) {
      const r = this.result; this.linkPlan = false;
      if (step.state === 'released' && r) {
        const growth = Math.max(0, this.pair.current.progress - r.startSpan) * 6.9;
        const strength = clamp(this.charge * growth / 0.19, 0, 1);
        r.from = this.pairLast?.a ?? r.from; r.to = this.pairLast?.b ?? r.to; r.span = this.pair.current.progress;
        r.energy = strength; r.result = strength > .91 ? '超频脉冲' : strength > .037 ? '星桥成形' : '可成形 · 拉开释放';
        if (growth > 0.11) { const p = this.pairLast ?? { a: r.from, b: r.to }; this.burst = { at: frame.timestamp, x: ((p.a.x + p.b.x) * .5 - .5) * 8.2, y: -(p.a.y + p.b.y - .5) * 6.5, strength: .26 + strength * .26 }; this.state = strength > .037 ? `RELEASE · ${r.result}` : 'RELEASE · TIDAL WAVE'; this.resultSpanningAt = frame.timestamp; soundSynth.playPulse(undefined, 'duet-release'); }
        this.snapState = `释放：${r.result}。当前已凝聚 ${Math.round(this.charge * 100)}%；保留力场释放效果。`;
      }
      if (this.result && this.result.energy < .037 && step?.state === 'cancelled') this.result = null;
        this.pair.reset(); this.charge *= .8; this.screenScale += (.76 - this.screenScale) * .25;
        this.resultSpanningAt = frame.timestamp;
    }
    if (!a || !b) { if (step?.state !== 'released') this.pair.reset(); this.linkPlan = false; }
    const target = 1;
    this.screenScale += (target - this.screenScale) * (1 - Math.exp(-frame.dt * 1.65));
    if (this.screenScale < .055) this.screenScale = 1; // never divide by a near-zero compressed field when rebounding
    if (prior === 'engaged' && !this.linkPlan) this.screenScale = Math.max(0.95, this.screenScale);
  }
  private handPointToScene(x: number, y: number): THREE.Vector3 {
    // Primary grab point uses cursor, but forces live on the same camera plane as particles.
    return new THREE.Vector3((x - .5) * 8.0, -(y - .5) * 7.2 + .27, .3).applyAxisAngle(new THREE.Vector3(0, 1, 0), -this.rotY).applyAxisAngle(new THREE.Vector3(1, 0, 0), -this.rotX);
  }
  public update(frame: HandFrame): void {
    if (!this.root || !this.fxCtx || !this.renderer || !this.scene || !this.camera || !this.points) return;
    this.lastNow = frame.timestamp; const dt = Math.min(.045, frame.dt); const now = frame.timestamp;
    this.reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const present = new Map(frame.hands.map(h => [h.trackingId, h]));
    for (const h of frame.hands) {
      let s = this.held.get(h.trackingId);
      if (!s) { s = { latest: h, seenAt: now, pinch: idleHold(), edges: new GestureEdgeLatch(), effect: '', char: 'idle', started: false, swipeAt: -Infinity, baseX: h.cursor.x, baseY: h.cursor.y }; this.held.set(h.trackingId, s); }
      s.latest = h; s.seenAt = now;
    }
    for (const [id, s] of this.held) {
      if (present.has(id)) continue;
      const off = now - s.seenAt;
      if (s.started) { s.started = false; if (this.chargeId === id) { this.notice = { title: '追踪中断', detail: '蓄力已取消，不会把丢手当作松拳释放。', tone: 'warn' }; this.charge = 0; this.chargeId = -1; } }
      if (off > 300) { s.pinch.active = false; this.held.delete(id); }
    }
    this.applyDuet(frame);
    const linked = this.pair.current.state === 'engaged';
    for (const hand of frame.hands) {
      const s = this.held.get(hand.trackingId)!;
      const pose = hand.gesture as GesturePose;
      const p = hand.isPinching;
      if (p && hand.pinchJustStarted && s.pinch.active) s.pinch.cancelled = true;
      const phase = advanceHold(s.pinch, p, now, hand.pinchJustStarted);
      const e = s.edges.next(pose, now, phase === 'engaged', hand.pinchJustStarted);
      if (e?.phase === 'ready' && e.pose === 'VICTORY') { s.effect = '剪刀手 = 切换形态，不是菜单命令'; }
      if (hand.gesture === 'VICTORY' && !linked && hand.fingerCurls[0] > 0.25 && now - this.lastVictory > 950) {
        this.lastVictory = now; this.selectFormation(this.formation + 1, '手势形态', hand.cursor.x * 2 - 1); s.effect = `切换到 · ${FORMATIONS[this.formation].label}`;
        s.edges.cancel(now);
      }
      if (e?.pose === 'FIST' && e.phase === 'engaged') s.effect = '握拳蓄力 · 松手触发定向冲击';
      if (linked && hand.isPinching) { s.pinch = idleHold(); s.edges.cancel(now); s.char = 'active'; s.effect = '双掌约束中 · 拉开释放'; }
      else if (phase === 'engaged') {
        s.char = 'active';
        if (linked && hand.gesture === 'OPEN_PALM') { s.effect = '保持通路 · 开合塑造星桥'; }
        else if (pose === 'FIST') { s.effect = '握拳蓄力 · 松手触发定向冲击'; }
        else if (pose === 'OPEN_PALM') { s.effect = '推开附近星尘 · 横扫形成冲击带'; }
        else if (pose === 'POINT') { s.effect = '轻点推开局部粒子'; }
    else if (pose === 'VICTORY') { s.effect = this.formationLine(); s.char = 'active'; }
        else { s.effect = '\u0000'; s.char = 'idle'; }
      } else if (!s.pinch.active || phase === 'cancelled') { s.char = 'idle'; }
      if (s.char === 'active') this.updateForce(hand, now);
      else if (s.started) { s.started = false; if (this.chargeId === hand.trackingId) { this.charge = 0; this.chargeId = -1; } }
    }
    this.instruction = this.guideLine();
    if (this.pendingRelease) {
      const r = this.pendingRelease; this.pendingRelease = null;
      this.burst = { at: now, x: r.x, y: r.y, strength: r.strength }; this.charge = 0; this.state = `RELEASE · ${Math.round(r.strength * 100)}%`;
      soundSynth.noise(0.19, r.strength, (r.x / 4 + 1) / 2, 'release');
    }
    if (this.chargeId >= 0 && !this.held.get(this.chargeId)?.started) { this.chargeId = -1; this.charge = 0; }
    if (!linked) {
      this.state = this.pendingRelease ? 'HOLD → RELEASE' : this.burst && now - this.burst.at < 920 ? 'TIDAL WAVE' : this.charge > 0 ? `蓄力 ${Math.round(this.charge * 100)}%` : this.result && this.result.energy > .037 ? `保留 · ${this.result.result}` : 'FREE FIELD';
    }
    this.step(frame, dt, now);
    this.renderFx(frame, now);
    this.root.style.setProperty('--force', clamp(this.charge, 0, 1).toFixed(3));
    if (this.goalEl) this.goalEl.textContent = this.instruction;
  }
  private step(frame: HandFrame, dt: number, now: number): void {
    const linked = this.pair.current.state === 'engaged';
    const active = [...this.held.values()].filter(h => h.seenAt === now && h.char === 'active' && h.latest);
    const fist = active.find(h => h.latest?.gesture === 'FIST');
    if (linked) {
      // A core collapse has a real flow visual, but never annihilates the scale/hierarchy of the linked hands.
      this.rotY += dt * .16; this.rotX += (-.10 - this.rotX) * dt * 1.09;
    } else if (active.length === 0) { this.rotY += dt * .10; this.rotX += (.17 - this.rotX) * dt * .46; }
    else {
      if (!fist) this.rotY += dt * .12;
      if (active.every(h => h.latest?.gesture === 'OPEN_PALM') && frame.hands.length === 2 && this.pair.current.state === 'ready') this.rotY += dt * .13;
    }
    const activePoints = this.points!;
    activePoints.rotation.set(this.rotX, this.rotY, 0); activePoints.scale.setScalar(this.screenScale);
    // Screen-space constraints: map the last duet endpoints into the unrotated field frame.
    const pa = linked ? this.handPointToScene(this.pair.current.a.x, this.pair.current.a.y) : null;
    const pb = linked ? this.handPointToScene(this.pair.current.b.x, this.pair.current.b.y) : null;
    const fields = active.filter(h => h.latest && h.latest.gesture !== 'VICTORY').map(h => {
      const hand = h.latest!; const pose = hand.gesture;
      const pt = this.pointer(hand);
      this.anchorPos.copy(pt);
      return { id: hand.trackingId, x: pt.x, y: pt.y, radius: pose === 'FIST' ? 4.70 : pose === 'OPEN_PALM' ? 1.72 : .96, force: pose === 'FIST' ? -1 : 1, strength: pose === 'FIST' ? 1 + this.charge * 2.55 : pose === 'OPEN_PALM' ? .81 : .84, z: pt.z };
    });
    if (this.chargeId >= 0 && fields.some(f => f.id === this.chargeId)) this.state = `蓄力 ${Math.round(this.charge * 100)}%`;
    const wave: Burst | null = this.burst ? { at: this.burst.at, x: this.burst.x, y: this.burst.y, strength: this.burst.strength } : null;
    const spring = linked ? 2.97 : fist ? 1.16 : 3.9;
    const damping = Math.exp(-dt * (linked ? 3.05 : fields.some(f => f.force < 0) ? 2.70 : 4.38));
    const goalMix = 1 - Math.exp(-dt * (this.morphUntil > now ? 3.2 : 4.45));
    const wisp = this.morphAt > -Infinity ? Math.exp(-Math.max(0, now - this.morphAt) / 700) : 0;
    // Attraction and exclusion share these buffers. Memory access is linear (no per-frame allocation in the inner loop).
    for (let i = 0; i < COUNT; i++) {
      const i3 = i * 3;
      let px = this.pos[i3], py = this.pos[i3 + 1], pz = this.pos[i3 + 2];
      let ax = (this.baseGoal[i3] - px) * spring, ay = (this.baseGoal[i3 + 1] - py) * spring, az = (this.baseGoal[i3 + 2] - pz) * spring;
      // A moving sway of the base should change the layout, not introduce unbounded energy.
      const ripple = this.reduced ? 0 : Math.sin(now * .00055 + pz * 0.59 + py * .31) * .051;
      ax += ripple; az += Math.cos(now * .00037 + py * .64) * .035;
      for (const f of fields) {
        const fx = px - f.x, fy = py - f.y, fz = pz * .59 - f.z;
        const d2 = fx * fx + fy * fy + fz * fz + .32;
        if (f.force < 0) {
          // The singularity has a non-zero captured radius. Particles lose most energy, not the entire ring.
          const d = Math.sqrt(d2); const r = Math.min(f.radius, d);
          const pull = (d < .65 ? .8 : (1 - r / f.radius) * .9) * f.strength;
          ax -= fx / d * pull * 3.7 + fz / d * pull * 1.57; ay -= fy / d * pull * 3.7 - fz / d * pull * 1.0; az -= fz / d * pull * 3.5;
          if (d < 0.22) { px += (fx / d) * .022; py += (fy / d) * .022; pz += (fz / d) * .022; px = clamp(px, -6, 6); py = clamp(py, -5.6, 5.6); pz = clamp(pz, -6, 6); }
        } else {
          const reach2 = f.radius * f.radius * (this.motionScale ?? 1); if (d2 < reach2) {
            const strength = (1 - Math.sqrt(d2) / Math.sqrt(reach2)); const push = strength * strength * f.strength * (f.force < .99 ? 3.03 : 3.73);
            ax += fx / Math.sqrt(d2) * push; ay += fy / Math.sqrt(d2) * push + strength * .19; az += fz / Math.sqrt(d2) * push * .69;
          }
        }
      }
      if (linked && pa && pb) {
        // Constrain cross-particles into a flowing band. Particles beyond the belt spring back, not disappear.
        const dx = pb.x - pa.x, dy = pb.y - pa.y, len2 = Math.max(.1, dx * dx + dy * dy);
        const t = clamp(((px - pa.x) * dx + (py - pa.y) * dy) / len2, 0, 1);
        const x0 = pa.x + dx * t, y0 = pa.y + dy * t, z0 = .62 + Math.sin(t * Math.PI * 2.7 + now * .0022) * .55;
        const rad = .43 + .075 * Math.sin(t * 15.5);
        const ddx = px - x0, ddy = py - y0, ddz = pz - z0; const dd = Math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz + .13);
        if (dd < 2.37 && (i % 3 !== 0 || this.charge > .42)) {
          const k = (1 - dd / 2.37) * 1.01 + .11 * this.charge;
          ax += (x0 + ddx / dd * rad - px) * k * 1.03; ay += (y0 + ddy / dd * rad - py) * k * 1.03; az += (z0 + ddz / dd * rad - pz) * k * .95;
        }
      } else if (wave && now - wave.at < 560) {
        const dx = px - wave.x, dy = py - wave.y, d = Math.sqrt(dx * dx + dy * dy + pz * pz * .34 + .23);
        const waveRadius = .37 + (now - wave.at) * .0058, delta = d - waveRadius;
        if (Math.abs(delta) < .75 && pz > -.9) { const k = (1 - Math.abs(delta) / .75) * wave.strength * 5.1; ax += dx / d * k; ay += dy / d * k; az += pz / d * .64 * k; }
      }
      const vx = (this.vel[i3] + ax * dt) * damping, vy = (this.vel[i3 + 1] + ay * dt) * damping, vz = (this.vel[i3 + 2] + az * dt) * damping;
      this.vel[i3] = vx; this.vel[i3 + 1] = vy; this.vel[i3 + 2] = vz;
      this.pos[i3] = px + vx * dt; this.pos[i3 + 1] = py + vy * dt; this.pos[i3 + 2] = pz + vz * dt;
      this.base[i3] += (this.baseGoal[i3] - this.base[i3]) * goalMix; this.base[i3 + 1] += (this.baseGoal[i3 + 1] - this.base[i3 + 1]) * goalMix; this.base[i3 + 2] += (this.baseGoal[i3 + 2] - this.base[i3 + 2]) * goalMix;
      const colMix = 1 - Math.exp(-dt * 4.35);
      for (let j = 0; j < 3; j++) this.colors[i3 + j] += (this.targetColors[i3 + j] - this.colors[i3 + j]) * colMix;
      const u = wisp > .012 ? Math.exp(-Math.max(0, now - this.morphAt) / 470) : 0;
      this.drawPos[i3] = this.base[i3] + (px - this.base[i3]) + Math.sin(this.seeds[i3 + 1] * 13 + now * .002) * u * .25;
      this.drawPos[i3 + 1] = this.base[i3 + 1] + (py - this.base[i3 + 1]) + Math.cos(this.seeds[i3] * 9 + now * .002) * u * .23;
      this.drawPos[i3 + 2] = this.base[i3 + 2] + (pz - this.base[i3 + 2]);
    }
    const geom = activePoints.geometry, pos = geom.getAttribute('position') as THREE.BufferAttribute, color = geom.getAttribute('color') as THREE.BufferAttribute; pos.needsUpdate = true; color.needsUpdate = true;
    if (this.dots) { this.dots.geometry.getAttribute('position').needsUpdate = true; this.dots.rotation.set(this.rotX, this.rotY, 0); this.dots.scale.setScalar(this.screenScale); (this.dots.material as THREE.PointsMaterial).opacity = linked ? .78 : .25 + this.charge * .25; }
    if (this.burst && now - this.burst.at > 1000) this.burst = null;
    if (this.morphUntil < now) this.morphAt = -Infinity;
    const look = activePoints.material as THREE.PointsMaterial; look.size = .105 + this.charge * .017;
    this.renderer!.render(this.scene!, this.camera!);
    this.dockButtons.forEach((b, i) => b.classList.toggle('incoming', i === this.formation && this.morphUntil > now));
  }
  // Mapping to the original 3D-space direction makes the shock pulse visible in all particle lobes.
  private renderFx(_frame: HandFrame, now: number): void {
    const fxCanvas = this.fxCtx; const w = this.width, h = this.height;
    if (!fxCanvas) return;
    const ctx: CanvasRenderingContext2D = fxCanvas;
    ctx.clearRect(0, 0, w, h);
    this.drawPads = [];
    const linked = this.pair.current.state === 'engaged';
    const points = this.pairLast;
    if (linked && points) {
      const { a, b } = points;
      const grad = ctx.createLinearGradient(a.x, a.y, b.x, b.y); grad.addColorStop(0, '#8bfcdf'); grad.addColorStop(0.46, 'rgba(232,255,255,.87)'); grad.addColorStop(1, '#8bfcdf');
      ctx.save(); ctx.strokeStyle = grad; ctx.lineWidth = 1.7; ctx.shadowColor = '#66ffdc'; ctx.shadowBlur = 6; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); ctx.shadowBlur = 0;
      for (let j = 0; j < 16; j++) {
        const u = this.reduced ? (j + .02) / 16 : ((j / 16 + now * .00011 * (1 + this.charge * .28)) % 1), x = a.x + (b.x - a.x) * u, y = a.y + (b.y - a.y) * u + Math.sin(u * Math.PI * 3.0 + now * .0025) * (10 + this.charge * 4.5) * Math.sin(u * Math.PI);
        ctx.fillStyle = '#d6fff3'; ctx.globalAlpha = .31 + .56 * (this.charge * Math.sin(u * Math.PI)); ctx.beginPath(); ctx.arc(x, y, 1 + (j % 4) * .36, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.globalAlpha = 1; ctx.restore();
    } else if (this.pair.current.state === 'ready') {
      const a = this.pair.current.a, b = this.pair.current.b;
      ctx.save(); ctx.strokeStyle = 'rgba(166,234,233,.47)'; ctx.lineWidth = 1.1; ctx.setLineDash([4, 9]); ctx.beginPath(); ctx.moveTo(a.x * w, a.y * h); ctx.lineTo(b.x * w, b.y * h); ctx.stroke(); ctx.restore();
      this.labelPlaced(ctx, '对齐双掌 · 保持通路', (a.x + b.x) * .5 * w, (a.y + b.y) * .5 * h - 22, '#d4fff2');
    }
    if (!linked && this.result && this.pair.current.state !== 'ready' && now - this.resultSpanningAt < 2300) {
      const r = this.result; const ax = r.from.x * w, ay = r.from.y * h, bx = r.to.x * w, by = r.to.y * h, energy = clamp(r.energy, 0, 1); ctx.save();
      if (energy > .037) {
        ctx.strokeStyle = energy > .84 ? '#ffd49e' : '#b4fff0'; ctx.globalAlpha = energy * .93; ctx.lineWidth = 1.2 + energy * 1.45; ctx.shadowColor = energy > .84 ? '#ffaf66' : '#8bffe0'; ctx.shadowBlur = 7;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.quadraticCurveTo((ax + bx) / 2, (ay + by) / 2 + Math.sin(now * .002) * 9, bx, by); ctx.stroke(); ctx.shadowBlur = 0;
        ctx.fillStyle = energy > .84 ? '#ffc789' : '#b4fff0'; ctx.globalAlpha = energy; ctx.font = '10px sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'center';
        for (let i = 0; i < 7; i++) { const f = (now * .000096 * (0.56 + energy * .55) + i / 7) % 1; ctx.globalAlpha = energy * Math.sin(f * Math.PI); ctx.fillText('✦', ax + (bx - ax) * f, ay + (by - ay) * f + Math.sin(f * Math.PI) * 13); }
      }
      this.labelPlaced(ctx, `${r.result} · 轨迹保留`, (ax + bx) / 2, (ay + by) / 2 - 27, energy > .84 ? '#ffd29c' : '#a8efea'); ctx.restore();
    }
    if (linked) {
      const a = this.pairLast?.a ?? { x: .36 * w, y: .47 * h }, b = this.pairLast?.b ?? { x: .66 * w, y: .47 * h };
      this.labelPlaced(ctx, `CONSTRAINT  /  ${Math.round(this.charge * 100)}%   ×${this.pair.current.progress.toFixed(2)}`, (a.x + b.x) / 2, (a.y + b.y) / 2 - 26, '#d8fff2');
    }
    const hits = this.burst;
    if (hits && now - hits.at < 920) {
      const age = (now - hits.at) / 1000, cx = hits.x * w, cy = hits.y * h, r = 14 + age * 410 * (.63 + hits.strength * .34);
      ctx.save(); ctx.strokeStyle = '#8ad7ff'; ctx.globalAlpha = (1 - age / .92) * .27 * hits.strength;
      ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha *= .50; ctx.beginPath(); ctx.arc(cx, cy, r * .69, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
    }
    for (const s of this.held.values()) {
      const h = s.latest; if (!h || s.seenAt !== now) continue;
      const curls = h.fingerCurls;
      const pointX = Number(curls[1]), pointY = Number(curls[2]), pointZ = Number(curls[3]), pointW = Number(curls[4]);
      const palmFlex = 1 - (pointX + pointY + pointZ + pointW) / 4;
      const renderedPoint = this.pointer(h); const pointScreenX = Number(renderedPoint.x);
      const pcw = Number(w), pch = Number(this.height), palmX = Number(h.palmCenter.x) * pcw, palmY = Number(h.palmCenter.y) * pch;
      const palmHue = linked && h.gesture === 'OPEN_PALM' ? '#8fffe1' : s.char === 'active' ? (h.gesture === 'FIST' ? '#ffa38e' : '#a0ffdf') : '#7adce8';
      const palmState: PalmAnchor['state'] = linked && h.gesture === 'OPEN_PALM' ? 'engaged' : s.char === 'active' ? 'engaged' : this.pair.current.state === 'ready' && h.gesture === 'OPEN_PALM' ? 'ready' : 'idle';
      const renderedPalm: PalmAnchor = { x: palmX, y: palmY, radius: Math.max(21, Math.min(58, pcw * .037)), flexibility: Math.max(.28, palmFlex), color: palmHue, state: palmState, gesture: h.gesture };
      this.drawPads.push({ ...renderedPalm, lid: h.trackingId });
      if (s.char !== 'active') continue;
      ctx.save(); const px = Number(h.cursor.x) * pcw, py = Number(h.cursor.y) * pch, r = 14 + this.charge * 6 + Math.sin(now * .009) * 1.7;
      ctx.strokeStyle = h.gesture === 'FIST' ? '#ffbb96' : '#a5fff1'; ctx.globalAlpha = .84; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(px, py, r, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([2, 5]); ctx.globalAlpha = .44; ctx.beginPath(); ctx.arc(px, py, r + 6, now * .002, now * .002 + Math.PI * 1.4); ctx.stroke(); ctx.restore();
      if (h.gesture === 'FIST') {
        ctx.save(); const rad = Number(pointScreenX) / 3.25 * pcw, px0 = pcw / 2, py0 = palmY;
        ctx.strokeStyle = '#ffb385'; ctx.globalAlpha = .31 + this.charge * .29; ctx.lineWidth = 1.15; ctx.beginPath(); ctx.arc(px0 + rad * Math.cos(this.rotY), py0, 25 + this.charge * 13, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.ellipse(px0 + rad * Math.cos(this.rotY) * .95, py0 + 7, 38 + this.charge * 18, 10 + this.charge * 3, -.22, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
      }
      this.labelFor(ctx, s.effect.replace(/\u0000/g, ''), px, py + 33, linked && h.gesture === 'OPEN_PALM' ? '#cffcec' : '#d5f6ff');
    }
    for (const p of this.drawPads) renderPalm(ctx, p, now, this.reduced, this.foreground);
    // A brief but legible release progress fills as a fist stays closed. It never resets the field after a drop.
    if (this.charge > .01 && !linked && this.chargeId >= 0) {
      const p = [...this.drawPads].find(p => p.lid === this.chargeId);
      if (p) {
        ctx.save(); ctx.strokeStyle = '#ffcc9d'; ctx.lineWidth = 2.1; ctx.beginPath(); ctx.arc(p.x, p.y, p.radius + 15, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * clamp(this.charge, 0, 1)); ctx.stroke(); ctx.restore();
      }
    }
  }
  private labelPlaced(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
    ctx.save(); ctx.font = '600 10px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; const w = ctx.measureText(text).width + 15;
    ctx.fillStyle = 'rgba(3,11,22,.76)'; ctx.strokeStyle = '#8bf3df44'; ctx.beginPath(); ctx.roundRect(x - w / 2, y - 11, w, 22, 4); ctx.fill(); ctx.stroke();
    ctx.fillStyle = color; ctx.fillText(text, x, y + .5); ctx.restore();
  }
  private labelFor(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
    if (!text || text.charCodeAt(0) === 0) return;
    ctx.save(); ctx.font = '500 10px "Space Grotesk", "Microsoft YaHei", sans-serif'; ctx.textBaseline = 'middle'; ctx.fillStyle = color; const tw = ctx.measureText(text).width; const lx = clamp(x - tw / 2, 6, this.width - tw - 8), ly = clamp(y, 98, this.height - 65);
    ctx.fillStyle = 'rgba(3,10,19,.77)'; ctx.beginPath(); ctx.roundRect(lx - 6, ly - 10, tw + 12, 20, 4); ctx.fill(); ctx.fillStyle = color; ctx.fillText(text, lx, ly + .5); ctx.restore();
  }
  public getTelemetry(): TelemetryItem[] {
    return [{ label: '当前形态', value: FORMATIONS[this.formation].label }, { label: '动能储存', value: `${Math.round(this.charge * 100)}%` }, { label: '力场状态', value: this.state }, { label: '空间倍率', value: `${this.screenScale.toFixed(2)}×` }];
  }
  public getGuide(): GestureGuideItem[] {
    return [{ gesture: '捏合抓旋', action: '保持抓握旋转星场，松开保留旋转惯性' }, { gesture: '握拳 → 松开', action: '蓄力，松手在原位置产生冲击；丢手不释放' }, { gesture: '张开双掌', action: '保持相向对齐形成星桥，开拉/收拢改变约束；分开释放并保留轨迹' }, { gesture: '张开单掌', action: '推开附近粒子；向侧面挥动形成扫场波' }, { gesture: '剪刀手', action: '保持一下切换四种粒子形态，不与菜单控制重叠' }];
  }
  public inspectPalm(trackingId: number): PalmAnchor | undefined { return this.drawPads?.find(p => p.lid === trackingId); }
  public inspectHand(trackingId: number): { color: string; state: 'idle' | 'ready' | 'engaged' | 'denied'; action: string } {
    const s = this.held.get(trackingId), p = this.drawPads?.find(p => p.lid === trackingId);
    return { color: p?.color ?? '#78cde1', state: p?.state ?? 'idle', action: s?.effect?.replace(/\u0000/g, '') || '' };
  }
  public getCurrentLine(): string { return this.goalEl?.textContent ?? '捏合抓旋；握拳蓄力，松开释放；双掌相对保持后可开合。'; }
  public getNotice() { const n = this.notice; this.notice = null; return n; }
  public onCanvasBackdrop(visible: boolean): void { this.foreground = visible; }
  public resetGesture(): void {
    this.held.clear(); this.pair.reset(); this.pairLast = null; this.linkPlan = false; this.pendingRelease = null; this.charge = 0; this.chargeId = -1; this.pulse = null; this.burst = null; this.result = null; this.dockButtons.forEach(b => b.classList.remove('incoming')); soundSynth.cancelAll();
  }
  public resize(width: number, height: number): void {
    this.width = Math.max(1, width); this.height = Math.max(1, height);
    if (this.renderer && this.camera) { this.camera.aspect = this.width / this.height; this.camera.updateProjectionMatrix(); this.renderer.setSize(this.width, this.height); }
    if (this.fxCanvas && this.fxCtx) { const dpr = Math.min(window.devicePixelRatio || 1, 1.5); this.fxCanvas.width = Math.round(this.width * dpr); this.fxCanvas.height = Math.round(this.height * dpr); this.fxCtx.setTransform(dpr, 0, 0, dpr, 0, 0); }
  }
  public unmount(): void {
    this.resetGesture(); this.points?.geometry.dispose(); (this.points?.material as THREE.Material | undefined)?.dispose(); this.dots?.geometry.dispose(); (this.dots?.material as THREE.Material | undefined)?.dispose();
    this.glowTex?.dispose(); this.renderer?.dispose(); this.renderer?.domElement.remove(); this.root?.remove();
    this.root = null; this.scene = null; this.camera = null; this.points = null; this.dots = null; this.renderer = null; this.glowTex = null; this.fxCanvas = null; this.fxCtx = null; this.goalEl = null;
  }
}

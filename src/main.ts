import './styles/hud.css';
import { HandTracker } from './core/handTracker';
import { SkeletonRenderer } from './core/skeletonRenderer';
import { soundSynth } from './core/soundSynth';
import { AirCanvasModule } from './modules/airCanvasModule';
import { AirCursorModule } from './modules/airCursorModule';
import { ParticleFieldModule } from './modules/particleFieldModule';
import type { ExperimentModule, HandFrame } from './types/hand';

type ViewMode = 'pip' | 'ar' | 'hidden';
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** The shell owns desktop inputs and device state, never the meaning of a gesture. */
export class KineticLabApp {
  private stage!: HTMLElement;
  private skeletonCanvas!: HTMLCanvasElement;
  private video!: HTMLVideoElement;
  private cameraFrame!: HTMLElement;
  private tabsEl!: HTMLElement;
  private topbar!: HTMLElement;
  private statusPill!: HTMLElement;
  private statusLabel!: HTMLElement;
  private btnCamera!: HTMLButtonElement;
  private btnCameraText!: HTMLElement;
  private btnDual!: HTMLButtonElement;
  private btnView!: HTMLButtonElement;
  private btnSkeleton!: HTMLButtonElement;
  private btnSound!: HTMLButtonElement;
  private btnHud!: HTMLButtonElement;
  private btnGuide!: HTMLButtonElement;
  private panel!: HTMLElement;
  private guidePanel!: HTMLElement;
  private tracker: HandTracker;
  private skeleton: SkeletonRenderer;
  private modules: ExperimentModule[];
  private activeModule: ExperimentModule | null = null;
  private tabButtons: HTMLButtonElement[] = [];
  private camView: ViewMode = 'pip';
  private raf = 0;
  private lastUiSync = 0;
  private lastNotice = '';
  private lastNoticeAt = 0;
  private switchError = '';
  private resizeObserver: ResizeObserver | null = null;
  private cameraToken = 0;
  private soundArmed = false;
  private revealedLine = '';

  constructor() {
    // The browser may replace nodes between module evaluation and the first animation frame.
    // Use the inert template as the attachment source; never query a one-time shell that can go stale.
    const ui = document.getElementById('ui') as HTMLTemplateElement | null;
    if (ui) document.body.replaceChildren((ui.content ?? ui).cloneNode(true) as Node);
    const liveRoot = document.getElementById('app');
    this.stage = liveRoot?.querySelector('.experiment-stage') as HTMLElement;
    this.skeletonCanvas = liveRoot?.querySelector('.skeleton-canvas') as HTMLCanvasElement;
    this.video = liveRoot?.querySelector('#webcam-video') as HTMLVideoElement;
    this.cameraFrame = liveRoot?.querySelector('.camera-frame') as HTMLElement;
    this.tabsEl = liveRoot?.querySelector('.module-tabs') as HTMLElement;
    this.topbar = liveRoot?.querySelector('.hud-topbar') as HTMLElement;
    this.statusPill = liveRoot?.querySelector('.status-pill') as HTMLElement;
    this.statusLabel = liveRoot?.querySelector('.status-pill > span') as HTMLElement;
    this.btnCamera = liveRoot?.querySelector('.hud-btn-primary') as HTMLButtonElement;
    this.btnCameraText = this.btnCamera;
    this.btnDual = liveRoot?.querySelector('button[data-action="sim-dual"]') as HTMLButtonElement;
    this.btnView = liveRoot?.querySelector('button[data-action="view"]') as HTMLButtonElement;
    this.btnSkeleton = liveRoot?.querySelector('button[data-action="hand-shape"]') as HTMLButtonElement;
    this.btnSound = liveRoot?.querySelector('button[data-action="sound"]') as HTMLButtonElement;
    this.btnHud = liveRoot?.querySelector('button[data-action="telemetry"]') as HTMLButtonElement;
    this.btnGuide = liveRoot?.querySelector('button[data-action="help"]') as HTMLButtonElement;
    this.panel = liveRoot?.querySelector('.telemetry-panel') as HTMLElement;
    this.guidePanel = liveRoot?.querySelector('.guide-panel') as HTMLElement;
    this.skeleton = new SkeletonRenderer(this.skeletonCanvas);
    this.tracker = new HandTracker(this.video, {
      onStatus: (status, msg) => this.onTraceStatus(status, msg),
      onSource: source => this.syncSource(source),
      onError: () => { this.setTrace('误差反馈', '追踪中断时已结束当前操作，不会把丢手当成松拳释放。', 'warn'); },
    });
    this.modules = [new AirCursorModule(), new ParticleFieldModule(), new AirCanvasModule()];
    this.initTabs(); this.bindControls();
    if ('ResizeObserver' in window) {
      this.resizeObserver = new ResizeObserver(() => { this.syncTop(); this.activeModule?.resize(window.innerWidth, window.innerHeight); this.measureHud(); });
      this.resizeObserver.observe(this.topbar);
    }
    window.addEventListener('resize', () => { this.handleResize(); });
    window.addEventListener('keydown', e => { if (e.key === 'Escape') this.closeOverlays(); });
    this.tracker.enableSimulator();
    this.switchModule(this.modules[0].id);
    this.syncSource('simulator');
    this.syncDual(); this.syncView(); this.armSound();
    this.raf = requestAnimationFrame(now => this.loop(now));
  }
  private initTabs(): void {
    this.tabsEl.replaceChildren();
    const labels = ['反应堆', '星尘场', '画板'];
    this.tabButtons = this.modules.map((m, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'module-tab'; b.dataset.modId = m.id;
      const num = document.createElement('span'); num.className = 'tab-code'; num.textContent = `MOD 0${i + 1}`;
      const label = document.createElement('span'); label.textContent = labels[i]; b.append(num, label);
      b.addEventListener('click', () => { this.switchModule(m.id); });
      this.tabsEl.appendChild(b); return b;
    });
  }
  private bindControls(): void {
    this.btnCamera.addEventListener('click', async () => {
      if (this.tracker.getSource() === 'camera') { this.tracker.enableSimulator(); return; }
      const token = ++this.cameraToken;
      this.btnCamera.disabled = true; this.btnCameraText.textContent = '正在准备摄像头…';
      try { await this.tracker.startCamera(token); }
      finally { if (token === this.cameraToken) this.btnCamera.disabled = false; }
    });
    this.btnDual.addEventListener('click', async () => {
      if (this.tracker.getSource() === 'simulator') {
        this.activeModule?.resetGesture?.(); this.tracker.toggleDualSim(); this.syncDual(); this.armSound(); return;
      }
      const next = this.tracker.getMaxHands() === 1 ? 2 : 1;
      this.btnDual.disabled = true; this.switchError = '';
      // Release the current controls before a single-hand camera reduction removes the owner.
      this.activeModule?.resetGesture?.();
      try { await this.tracker.setMaxHands(next); }
      catch { this.switchError = '未能切换追踪手数；已保留原模式。'; this.setTrace('切换没有完成', this.switchError, 'warn'); }
      finally { this.btnDual.disabled = false; this.syncDual(); }
    });
    this.btnView.addEventListener('click', () => {
      const order: ViewMode[] = ['pip', 'ar', 'hidden']; this.camView = order[(order.indexOf(this.camView) + 1) % order.length];
      this.syncView(); soundSynth.playTick(808, .035, .022, 0, 'view');
    });
    this.btnSkeleton.addEventListener('click', () => {
      this.skeleton.enabled = !this.skeleton.enabled;
      this.btnSkeleton.classList.toggle('active', this.skeleton.enabled); this.btnSkeleton.textContent = `手形:${this.skeleton.enabled ? '开' : '关'}`;
      this.btnSkeleton.setAttribute('aria-pressed', String(this.skeleton.enabled)); soundSynth.playTick(721, .04, .027, 0, 'view');
    });
    this.btnSound.addEventListener('click', () => {
      this.soundArmed = true; const on = soundSynth.toggle(); this.btnSound.classList.toggle('active', on); this.btnSound.textContent = `音效:${on ? '开' : '关'}`; this.btnSound.setAttribute('aria-pressed', String(on));
    });
    this.btnHud.addEventListener('click', () => { this.armSound(); this.panel.classList.toggle('collapsed'); this.btnHud.setAttribute('aria-expanded', String(!this.panel.classList.contains('collapsed'))); this.btnHud.classList.toggle('active', !this.panel.classList.contains('collapsed')); });
    this.btnGuide.addEventListener('click', () => {
      this.armSound(); this.guidePanel.classList.toggle('hidden');
      const expanded = !this.guidePanel.classList.contains('hidden'); this.btnGuide.setAttribute('aria-expanded', String(expanded)); this.btnGuide.classList.toggle('active', expanded);
      this.populateHelp();
    });
  }
  private armSound(): void {
    if (this.soundArmed) return; this.soundArmed = true;
    const arm = (): void => { this.soundArmed = false; window.removeEventListener('pointerdown', arm); window.removeEventListener('keydown', arm); };
    window.addEventListener('pointerdown', arm, { once: true }); window.addEventListener('keydown', arm, { once: true });
  }
  private closeOverlays(): void {
    if (!this.panel.classList.contains('collapsed')) {
      // Escape dismisses transient guidance, not settings or the camera source.
    }
    this.guidePanel.classList.add('hidden'); this.btnGuide.setAttribute('aria-expanded', 'false'); this.btnGuide.classList.remove('active');
  }
  private syncDual(): void {
    const isCam = this.tracker.getSource() === 'camera'; const dual = isCam ? this.tracker.getMaxHands() === 2 : this.tracker.isDualSimEnabled();
    this.btnDual.textContent = `${isCam ? '追踪' : '模拟'}:${dual ? '双手' : '单手'}`; this.btnDual.classList.toggle('active', dual); this.btnDual.setAttribute('aria-pressed', String(dual));
    this.btnDual.title = dual ? '当前支持双手，但单手仍可完成各模块的核心操作' : '单人单手可用；双手附加协作玩法';
    const simNote = document.querySelector('.sim-hint-bar');
    if (simNote) simNote.classList.toggle('dual', dual);
  }
  private syncSource(source: 'camera' | 'simulator'): void {
    const isCam = source === 'camera';
    this.btnCameraText.textContent = isCam ? '切换模拟' : '启动摄像头'; this.btnCamera.setAttribute('aria-pressed', String(isCam));
    this.btnView.disabled = !isCam; this.btnDual.disabled = false;
    this.btnCamera.disabled = false;
    const hint = document.querySelector('.sim-hint-bar'); hint?.classList.toggle('hidden', isCam);
    const trace = document.getElementById('trace-label'); if (trace) trace.textContent = isCam ? '真实摄像头 · 画面左右镜像' : '虚拟手势 · 可用鼠标和键盘操作';
    this.syncDual(); this.syncView();
  }
  private syncView(): void {
    this.cameraFrame.classList.remove('mode-pip', 'mode-ar', 'mode-hidden'); this.cameraFrame.classList.add(this.tracker.getSource() === 'camera' ? `mode-${this.camView}` : 'mode-hidden');
    this.btnView.textContent = `视图:${this.camView === 'pip' ? '画中画' : this.camView === 'ar' ? '透明底' : '隐藏'}`;
    const background = this.tracker.getSource() === 'camera' && this.camView === 'ar';
    document.body.classList.toggle('camera-backdrop', background);
    this.activeModule?.onCanvasBackdrop?.(background);
  }
  private onTraceStatus(status: string, msg: string): void {
    const pill = this.statusPill, label = this.statusLabel;
    pill.className = 'status-pill';
    if (status === 'loading') { pill.classList.add('status-loading'); label.textContent = '准备中'; }
    else if (status === 'error') { pill.classList.add('status-error'); label.textContent = '需要重试'; }
    else if (this.tracker.getSource() === 'camera') { pill.classList.add('status-camera'); label.textContent = '指令 LIVE'; }
    else { pill.classList.add('status-ready'); label.textContent = '虚拟手'; }
    this.setTrace(status === 'error' ? '摄像头未启用' : status === 'loading' ? '准备追踪' : '就绪', msg, status === 'error' ? 'warn' : 'info');
  }
  private setTrace(title: string, detail: string, tone: 'info' | 'success' | 'warn' = 'info'): void {
    const text = $('hud-toast-text'); const key = `${title}|${detail}|${tone}`;
    if (key === this.lastNotice && performance.now() - this.lastNoticeAt < 450) return;
    this.lastNotice = key; this.lastNoticeAt = performance.now(); text.replaceChildren();
    const strong = document.createElement('strong'); strong.textContent = title; const caption = document.createElement('span'); caption.textContent = detail;
    text.append(strong, caption);
    const toast = $('hud-toast'); toast.dataset.tone = tone; toast.classList.remove('show','pulse'); void toast.offsetWidth; toast.classList.add('show','pulse');
  }
  private populateHelp(): void {
    const list = $('gesture-guide-list'), module = this.activeModule; if (!list || !module) return; list.replaceChildren();
    for (const item of module.getGuide()) {
      const li = document.createElement('li'); const k = document.createElement('b'); k.textContent = item.gesture; const desc = document.createElement('p'); desc.textContent = item.action; li.append(k, desc); list.appendChild(li);
    }
    const note = $('gesture-guide-note'); if (note) note.textContent = this.activeModule?.getCurrentLine?.() ?? '';
  }
  private switchModule(id: string): void {
    const next = this.modules.find(m => m.id === id); if (!next || next === this.activeModule) return;
    // Release input semantics first; pending sliders roll back instead of committing on tab switch.
    this.activeModule?.resetGesture?.(); this.activeModule?.unmount(); this.stage.replaceChildren();
    this.activeModule = next; next.mount(this.stage); next.resize(window.innerWidth, window.innerHeight);
    if (this.tracker.getSource() === 'camera' && this.camView === 'ar') next.onCanvasBackdrop?.(true);
    for (const b of this.tabButtons) { const active = b.dataset.modId === next.id; b.classList.toggle('active', active); b.setAttribute('aria-current', active ? 'page' : 'false'); }
    $('mod-telem-title').textContent = `${next.code} / ${next.title}`; this.revealedLine = ''; this.populateHelp();
    this.setTrace(`${next.title} · 已就绪`, next.getCurrentLine?.() ?? '按提示开始，或打开帮助查看更多手势。', 'info');
  }
  private syncTop(): void {
    const r = this.topbar.getBoundingClientRect(); document.documentElement.style.setProperty('--hud-top-offset', `${Math.ceil(r.bottom + 10)}px`);
    document.documentElement.style.setProperty('--hud-bottom-offset', `${innerWidth < 960 ? 65 : 55}px`);
  }
  private measureHud(): void {
    // Expose stage region dimensions to responsive CSS, rather than assuming a fixed desktop size.
    document.documentElement.style.setProperty('--hud-height', `${window.innerHeight}px`);
    document.documentElement.style.setProperty('--hud-width', `${window.innerWidth}px`);
  }
  private handleResize(): void { this.syncTop(); this.measureHud(); this.skeleton.resize(innerWidth, innerHeight); this.activeModule?.resize(innerWidth, innerHeight); }
  private ui(frame: HandFrame): void {
    $('telem-fps').textContent = `${frame.fps} / ${frame.inferenceFps} Hz`; $('telem-hands').textContent = String(frame.hands.length); $('telem-latency').textContent = `${frame.inferenceMs.toFixed(1)} ms`;
    $('telem-source').textContent = frame.source === 'simulator' ? '虚拟手' : `本地 · ${this.tracker.getDelegate()}`;
    // Name the primary interaction, not a frozen model's index-0/left/right label.
    const by = new Map(frame.hands.map(h => [h.trackingId, this.activeModule?.inspectHand?.(h.trackingId)]));
    const best = [...frame.hands].sort((a, b) => Number(by.get(b.trackingId)?.state === 'engaged') - Number(by.get(a.trackingId)?.state === 'engaged'))[0];
    const look = best ? by.get(best.trackingId) : undefined;
    const code = $('gesture-code'), label = $('gesture-label'), box = $('gesture-readout');
    if (best && look) {
      const tone = look.state === 'engaged' ? 'engaged' : look.state === 'ready' ? 'ready' : look.state === 'denied' ? 'denied' : 'idle'; box.dataset.state = tone; code.textContent = tone === 'engaged' ? 'ACTIVE' : tone === 'ready' ? 'READY' : tone === 'denied' ? 'PAUSED' : 'STANDBY'; label.textContent = look.action || (tone === 'engaged' ? '已确认当前操作' : '等待手势');
      $('gesture-conf').textContent = `${frame.hands.length} ${frame.hands.length > 1 ? '手 · 双掌协同' : '手 · 单手可用'}`;
      $('telem-coords').textContent = `${Math.round(best.palmCenter.x * 100)}%, ${Math.round(best.palmCenter.y * 100)}%`;
      $('meter-pinch').style.width = `${Math.round(best.pinchStrength * 100)}%`; $('meter-pinch-val').textContent = `${Math.round(best.pinchStrength * 100)}%`;
      $('meter-open').style.width = `${Math.round(best.openness * 100)}%`; $('meter-open-val').textContent = `${Math.round(best.openness * 100)}%`;
    } else {
      box.dataset.state = 'idle'; code.textContent = 'READY'; label.textContent = frame.source === 'camera' ? '将手放进取景框' : '移动鼠标或使用上方按钮'; $('gesture-conf').textContent = '等待追踪'; $('telem-coords').textContent = '—';
      $('meter-pinch').style.width = '0%'; $('meter-pinch-val').textContent = '0%'; $('meter-open').style.width = '0%'; $('meter-open-val').textContent = '0%';
    }
    const mode = $('mode-label'); if (mode) mode.textContent = this.tracker.getSource() === 'camera' ? `手势模式 · ${frame.hands.length > 1 ? '双掌可用' : '单手可用'}` : `虚拟手势 · ${frame.source === 'simulator' ? frame.hands.length : 0} 点手`;
    const items = this.activeModule?.getTelemetry() ?? [];
    const list = $('mod-telem-list'); const same = list.children.length === items.length;
    if (!same) { list.replaceChildren(...items.map(() => { const row = document.createElement('div'); row.className = 'mod-telem-item'; row.append(document.createElement('span'), document.createElement('strong')); return row; })); }
    items.forEach((item, i) => { const cells = list.children[i]?.children; if (!cells) return; if (cells[0].textContent !== item.label) cells[0].textContent = item.label; if (cells[1].textContent !== item.value) cells[1].textContent = item.value; });
    if (this.activeModule?.getCurrentLine) { const line = this.activeModule.getCurrentLine(); if (line !== this.revealedLine) { this.revealedLine = line; const el = $('current-operation'); if (el) el.textContent = line; } }
    const notice = this.activeModule?.getNotice?.() ?? (this.switchError ? { title: this.switchError, detail: '可稍后重试，已保留原追踪模式。', tone: 'warn' as const } : null);
    if (notice) { this.switchError = ''; this.setTrace(notice.title, notice.detail, notice.tone); if (this.soundArmed) { const pt = notice.tone === 'warn' || notice.tone === 'success'; soundSynth.playTick(pt ? notice.tone === 'warn' ? 295 : 705 : 610, .044, .021, 0, 'notice'); } }
  }
  private loop(now: number): void {
    const frame = this.tracker.sampleFrame(now);
    this.activeModule?.update(frame); this.skeleton.render(frame, this.activeModule, window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false);
    if (now - this.lastUiSync >= 90) { this.lastUiSync = now; this.ui(frame); }
    this.raf = requestAnimationFrame(t => this.loop(t));
  }
  public dispose(): void { cancelAnimationFrame(this.raf); this.activeModule?.resetGesture?.(); this.activeModule?.unmount(); this.tracker.dispose(); this.resizeObserver?.disconnect(); soundSynth.cancelAll(); }
}

const app = new KineticLabApp();
window.addEventListener('beforeunload', () => app.dispose());
document.addEventListener('visibilitychange', () => { if (document.hidden) for (const el of document.querySelectorAll<HTMLElement>('[data-hud-control="true"]')) el.blur(); });

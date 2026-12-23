import './styles/hud.css';
import { HandTracker } from './core/handTracker';
import { SkeletonRenderer } from './core/skeletonRenderer';
import { soundSynth } from './core/soundSynth';
import { AirCanvasModule } from './modules/airCanvasModule';
import { AirCursorModule } from './modules/airCursorModule';
import { ParticleFieldModule } from './modules/particleFieldModule';
import { GESTURE_META, type ExperimentModule, type HandFrame } from './types/hand';

type CameraViewMode = 'pip' | 'ar' | 'hidden';

class KineticLabApp {
  private stageEl = document.getElementById('experiment-stage') as HTMLElement;
  private skeletonCanvas = document.getElementById('skeleton-canvas') as HTMLCanvasElement;
  private videoEl = document.getElementById('webcam-video') as HTMLVideoElement;
  private cameraFrameEl = document.getElementById('camera-frame') as HTMLElement;

  private tabsEl = document.getElementById('module-tabs') as HTMLElement;
  private statusPillEl = document.getElementById('status-pill') as HTMLElement;
  private statusLabelEl = document.getElementById('status-label') as HTMLElement;
  private btnCamera = document.getElementById('btn-camera') as HTMLButtonElement;
  private btnCameraText = document.getElementById('btn-camera-text') as HTMLElement;
  private btnSimDual = document.getElementById('btn-sim-dual') as HTMLButtonElement;
  private btnCamView = document.getElementById('btn-cam-view') as HTMLButtonElement;
  private btnSkeleton = document.getElementById('btn-skeleton') as HTMLButtonElement;
  private btnSound = document.getElementById('btn-sound') as HTMLButtonElement;
  private btnHudToggle = document.getElementById('btn-hud-toggle') as HTMLButtonElement;

  private telemetryPanel = document.getElementById('telemetry-panel') as HTMLElement;
  private telemFps = document.getElementById('telem-fps') as HTMLElement;
  private telemHands = document.getElementById('telem-hands') as HTMLElement;
  private telemLatency = document.getElementById('telem-latency') as HTMLElement;
  private telemCoords = document.getElementById('telem-coords') as HTMLElement;
  private telemSource = document.getElementById('telem-source') as HTMLElement;
  private gestureConf = document.getElementById('gesture-conf') as HTMLElement;
  private gestureCode = document.getElementById('gesture-code') as HTMLElement;
  private gestureLabel = document.getElementById('gesture-label') as HTMLElement;
  private gestureReadout = document.getElementById('gesture-readout') as HTMLElement;
  private meterPinch = document.getElementById('meter-pinch') as HTMLElement;
  private meterPinchVal = document.getElementById('meter-pinch-val') as HTMLElement;
  private meterOpen = document.getElementById('meter-open') as HTMLElement;
  private meterOpenVal = document.getElementById('meter-open-val') as HTMLElement;
  private modTelemTitle = document.getElementById('mod-telem-title') as HTMLElement;
  private modTelemList = document.getElementById('mod-telem-list') as HTMLElement;
  private guideList = document.getElementById('gesture-guide-list') as HTMLElement;

  private toastText = document.getElementById('hud-toast-text') as HTMLElement;
  private simHintBar = document.getElementById('sim-hint-bar') as HTMLElement;

  private tracker: HandTracker;
  private skeleton: SkeletonRenderer;
  private modules: ExperimentModule[];
  private activeModule: ExperimentModule | null = null;
  private tabButtons: HTMLButtonElement[] = [];

  private camViewMode: CameraViewMode = 'pip';
  private lastUiSync = 0;
  private rafId = 0;
  private lastAirTabSwitch = 0;
  private compactMode = false;
  private resizeRaf = 0;
  private lastW = 0;
  private lastH = 0;

  private scheduleResize = (): void => {
    if (this.resizeRaf) return;
    this.resizeRaf = requestAnimationFrame(() => {
      this.resizeRaf = 0;
      this.handleResize();
    });
  };

  private onOrientationChange = (): void => {
    this.scheduleResize();
    window.setTimeout(() => this.scheduleResize(), 280);
  };

  constructor() {
    this.skeleton = new SkeletonRenderer(this.skeletonCanvas);
    this.tracker = new HandTracker(this.videoEl, {
      onStatusChange: (status, message) => {
        this.toastText.textContent = message;
        this.updateStatusBadge(status);
      },
      onSourceChange: (source) => {
        const isCam = source === 'camera';
        this.btnCamera.classList.toggle('camera-active', isCam);
        this.simHintBar.classList.toggle('hidden', isCam);
        this.syncButtonLabels();
        this.syncCameraViewClass();
      },
    });

    this.modules = [
      new AirCursorModule(),
      new ParticleFieldModule(),
      new AirCanvasModule(),
    ];

    this.initTabs();
    this.bindControls();
    this.compactMode = window.matchMedia('(max-width: 860px)').matches;
    if (this.compactMode) {
      this.telemetryPanel.classList.add('collapsed');
      this.btnHudToggle.classList.remove('active');
    }
    this.syncButtonLabels();
    this.handleResize();
    window.addEventListener('resize', this.scheduleResize);
    window.addEventListener('orientationchange', this.onOrientationChange);
    window.visualViewport?.addEventListener('resize', this.scheduleResize);
    const topbar = document.querySelector('.hud-topbar');
    if (topbar && typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(() => this.syncHudTopOffset()).observe(topbar);
    }

    // Start immediately in responsive Simulator mode; user can enable real webcam with 1 click
    this.tracker.enableSimulator();
    this.switchModule(this.modules[0].id);
    this.startLoop();
  }

  private initTabs(): void {
    this.tabsEl.innerHTML = '';
    this.tabButtons = this.modules.map((mod) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'module-tab';
      btn.dataset.modId = mod.id;
      btn.innerHTML = `<span class="tab-code">${mod.code}</span><span>${mod.title}</span>`;
      btn.addEventListener('click', () => {
        this.switchModule(mod.id);
        soundSynth.playModeSwitch();
      });
      this.tabsEl.appendChild(btn);
      return btn;
    });
  }

  private bindControls(): void {
    this.btnCamera.addEventListener('click', async () => {
      if (this.tracker.getSource() === 'camera') {
        this.tracker.enableSimulator();
        soundSynth.playPinchRelease();
      } else {
        this.btnCamera.disabled = true;
        this.btnCameraText.textContent = this.compactMode ? '连接中...' : '连接摄像头...';
        const ok = await this.tracker.startCamera();
        this.btnCamera.disabled = false;
        if (!ok) {
          this.syncButtonLabels();
        } else {
          soundSynth.playModeSwitch();
        }
      }
    });

    this.btnSimDual.addEventListener('click', async () => {
      if (this.tracker.getSource() === 'camera') {
        const nextCount: 1 | 2 = this.tracker.getMaxHands() === 1 ? 2 : 1;
        await this.tracker.setMaxHands(nextCount);
        this.toastText.textContent =
          nextCount === 1
            ? '已切换至单手极速追踪（更低延迟、更高帧率）'
            : '已切换至双手追踪模式（支持双手缩放 3D 粒子与双笔绘画）';
      } else {
        this.tracker.toggleDualSim();
      }
      this.syncDualButtonLabel();
      soundSynth.playTick(760, 0.05, 0.04);
    });

    this.btnCamView.addEventListener('click', () => {
      const order: CameraViewMode[] = ['pip', 'ar', 'hidden'];
      const nextIdx = (order.indexOf(this.camViewMode) + 1) % order.length;
      this.camViewMode = order[nextIdx];
      this.syncCameraViewLabel();
      this.syncCameraViewClass();
      soundSynth.playTick(680, 0.04, 0.04);
    });

    this.btnSkeleton.addEventListener('click', () => {
      this.skeleton.enabled = !this.skeleton.enabled;
      this.btnSkeleton.classList.toggle('active', this.skeleton.enabled);
      this.syncSkeletonLabel();
      soundSynth.playTick(720, 0.04, 0.04);
    });

    this.btnSound.addEventListener('click', () => {
      const on = soundSynth.toggle();
      this.btnSound.classList.toggle('active', on);
      this.syncSoundLabel();
    });

    this.btnHudToggle.addEventListener('click', () => {
      const collapsed = this.telemetryPanel.classList.toggle('collapsed');
      this.btnHudToggle.classList.toggle('active', !collapsed);
      soundSynth.playTick(540, 0.04, 0.03);
    });
    this.btnHudToggle.classList.add('active');
  }

  private syncButtonLabels(): void {
    this.syncCameraButtonLabel();
    this.syncDualButtonLabel();
    this.syncCameraViewLabel();
    this.syncSkeletonLabel();
    this.syncSoundLabel();
  }

  private syncCameraButtonLabel(): void {
    const isCam = this.tracker.getSource() === 'camera';
    this.btnCameraText.textContent = isCam
      ? this.compactMode
        ? '模拟'
        : '切换模拟模式'
      : this.compactMode
        ? '摄像头'
        : '启动摄像头';
  }

  private syncCameraViewLabel(): void {
    const labels: Record<CameraViewMode, string> = this.compactMode
      ? { pip: '画中画', ar: 'AR背景', hidden: '隐藏' }
      : { pip: '视图: 画中画', ar: '视图: AR背景', hidden: '视图: 隐藏' };
    this.btnCamView.textContent = labels[this.camViewMode];
  }

  private syncSkeletonLabel(): void {
    const on = this.skeleton.enabled;
    this.btnSkeleton.textContent = this.compactMode ? (on ? '骨骼开' : '骨骼关') : on ? '骨骼: 开' : '骨骼: 关';
  }

  private syncSoundLabel(): void {
    const on = soundSynth.isEnabled();
    this.btnSound.textContent = this.compactMode ? (on ? '音效开' : '音效关') : on ? '音效: 开' : '音效: 关';
  }

  private syncDualButtonLabel(): void {
    if (this.tracker.getSource() === 'camera') {
      const twoHands = this.tracker.getMaxHands() === 2;
      this.btnSimDual.classList.toggle('active', twoHands);
      this.btnSimDual.textContent = this.compactMode
        ? twoHands
          ? '追踪: 双'
          : '追踪: 单'
        : twoHands
          ? '追踪: 双手'
          : '追踪: 单手极速';
    } else {
      const dual = this.tracker.isDualSimEnabled();
      this.btnSimDual.classList.toggle('active', dual);
      this.btnSimDual.textContent = this.compactMode
        ? dual
          ? '双手模拟: 开'
          : '双手模拟'
        : dual
          ? '双手模拟: 开'
          : '双手模拟';
    }
  }

  private syncCameraViewClass(): void {
    const isCam = this.tracker.getSource() === 'camera';
    this.cameraFrameEl.classList.remove('mode-pip', 'mode-ar', 'mode-hidden');
    if (!isCam) {
      this.cameraFrameEl.classList.add('mode-hidden');
    } else {
      this.cameraFrameEl.classList.add(`mode-${this.camViewMode}`);
    }
  }

  private updateStatusBadge(status: string): void {
    this.statusPillEl.className = 'status-pill';
    if (status === 'loading') {
      this.statusPillEl.classList.add('status-loading');
      this.statusLabelEl.textContent = 'LOADING AI';
    } else if (status === 'error') {
      this.statusPillEl.classList.add('status-error');
      this.statusLabelEl.textContent = 'CAM ERROR';
    } else if (this.tracker.getSource() === 'camera') {
      this.statusPillEl.classList.add('status-camera');
      this.statusLabelEl.textContent = 'CAM LIVE';
    } else {
      this.statusPillEl.classList.add('status-ready');
      this.statusLabelEl.textContent = 'SIMULATOR';
    }
  }

  private switchModule(id: string): void {
    const next = this.modules.find((m) => m.id === id);
    if (!next || next === this.activeModule) return;

    this.activeModule?.unmount();
    this.stageEl.innerHTML = '';

    this.activeModule = next;
    this.activeModule.mount(this.stageEl);
    this.activeModule.resize(window.innerWidth, window.innerHeight);

    this.tabButtons.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.modId === next.id);
    });

    this.modTelemTitle.textContent = `${next.code} // ${next.subtitle}`;
    this.guideList.innerHTML = next
      .getGuide()
      .map((g) => `<li><span class="guide-tag">${g.gesture}</span><span>${g.action}</span></li>`)
      .join('');
  }

  private handleResize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (w === this.lastW && h === this.lastH) return;
    this.lastW = w;
    this.lastH = h;
    const compact = w <= 860;
    if (compact !== this.compactMode) {
      this.compactMode = compact;
      this.telemetryPanel.classList.toggle('collapsed', compact);
      this.btnHudToggle.classList.toggle('active', !compact);
      this.syncButtonLabels();
    }
    this.syncHudTopOffset();
    this.skeleton.resize(w, h);
    this.activeModule?.resize(w, h);
  }

  private syncHudTopOffset(): void {
    const topbar = document.querySelector('.hud-topbar') as HTMLElement | null;
    if (topbar) {
      const rect = topbar.getBoundingClientRect();
      const offset = Math.ceil(rect.bottom + 10);
      document.documentElement.style.setProperty('--hud-top-offset', `${offset}px`);
    }
  }

  private checkAirTabInteraction(frame: HandFrame): void {
    if (frame.timestamp - this.lastAirTabSwitch < 600) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    for (const hand of frame.hands) {
      if (!hand.pinchJustStarted) continue;
      const px = hand.cursor.x * w;
      const py = hand.cursor.y * h;
      for (const btn of this.tabButtons) {
        const rect = btn.getBoundingClientRect();
        if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
          const targetId = btn.dataset.modId;
          if (targetId && targetId !== this.activeModule?.id) {
            this.lastAirTabSwitch = frame.timestamp;
            this.switchModule(targetId);
            soundSynth.playModeSwitch();
            return;
          }
        }
      }
    }
  }

  private syncTelemetryDom(frame: HandFrame): void {
    this.telemFps.textContent = `${frame.fps} FPS`;
    this.telemHands.textContent = String(frame.hands.length);
    this.telemLatency.textContent = `${frame.inferenceMs.toFixed(1)} ms`;
    const del = this.tracker.getDelegate();
    this.telemSource.textContent = frame.source === 'camera' ? `CAM·${del}` : 'SIM';

    // Sync dual-sim button state if toggled by keyboard shortcut '2'
    if (frame.source === 'simulator') {
      this.syncDualButtonLabel();
    }

    const primary = frame.hands[0];
    if (primary) {
      this.telemCoords.textContent = `${Math.round(primary.cursor.x * 100)}%, ${Math.round(primary.cursor.y * 100)}%`;
      const meta = GESTURE_META[primary.gesture];
      this.gestureCode.textContent = meta.code;
      this.gestureCode.style.color = meta.color;
      this.gestureLabel.textContent = meta.label;
      this.gestureReadout.style.borderColor = `${meta.color}66`;
      this.gestureConf.textContent = `${Math.round(primary.gestureConfidence * 100)}%`;

      const pinchPct = Math.round(primary.pinchStrength * 100);
      const openPct = Math.round(primary.openness * 100);
      this.meterPinch.style.width = `${pinchPct}%`;
      this.meterPinchVal.textContent = `${pinchPct}%`;
      this.meterOpen.style.width = `${openPct}%`;
      this.meterOpenVal.textContent = `${openPct}%`;
    } else {
      this.telemCoords.textContent = '---, ---';
      this.gestureCode.textContent = 'STANDBY';
      this.gestureCode.style.color = '#64748b';
      this.gestureLabel.textContent = '等待手势输入';
      this.gestureReadout.style.borderColor = 'rgba(0, 240, 255, 0.25)';
      this.gestureConf.textContent = '--%';
      this.meterPinch.style.width = '0%';
      this.meterPinchVal.textContent = '0%';
      this.meterOpen.style.width = '0%';
      this.meterOpenVal.textContent = '0%';
    }

    if (this.activeModule) {
      const items = this.activeModule.getTelemetry();
      this.modTelemList.innerHTML = items
        .map((item) => `<div class="mod-telem-item"><span>${item.label}</span><span>${item.value}</span></div>`)
        .join('');
    }
  }

  private startLoop(): void {
    const tick = (now: number): void => {
      const frame = this.tracker.sampleFrame(now);
      this.checkAirTabInteraction(frame);
      this.activeModule?.update(frame);
      this.skeleton.render(frame);

      if (now - this.lastUiSync > 66) {
        this.lastUiSync = now;
        this.syncTelemetryDom(frame);
      }

      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    if (this.resizeRaf) cancelAnimationFrame(this.resizeRaf);
    window.removeEventListener('resize', this.scheduleResize);
    window.removeEventListener('orientationchange', this.onOrientationChange);
    window.visualViewport?.removeEventListener('resize', this.scheduleResize);
    this.activeModule?.unmount();
    this.tracker.dispose();
  }
}

const app = new KineticLabApp();
window.addEventListener('beforeunload', () => app.dispose());

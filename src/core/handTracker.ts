import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import type { HandFrame, TrackedHand, TrackerSource, TrackerStatus, Vec2, Vec3 } from '../types/hand';
import { GestureClassifier } from './gestureClassifier';

const BASE_URL = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;
const LOCAL_WASM_PATH = `${BASE_URL}mediapipe/wasm`;
const CDN_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const LOCAL_MODEL_PATH = `${BASE_URL}mediapipe/hand_landmarker.task`;
const CDN_MODEL_PATH =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

type SimPose = 'OPEN_PALM' | 'PINCH' | 'FIST' | 'POINT' | 'VICTORY' | 'THUMB_UP';

export interface TrackerCallbacks {
  onStatusChange?: (status: TrackerStatus, message: string) => void;
  onSourceChange?: (source: TrackerSource) => void;
}

/**
 * Generates a realistic 21-landmark synthetic hand centered around `anchor`
 * so users without a camera (or in quick preview mode) can test every gesture.
 */
function buildSimulatedLandmarks(anchor: Vec2, pose: SimPose, flipX = false): Vec3[] {
  const dir = flipX ? -1 : 1;
  const scale = 0.145;
  // Place wrist below anchor so index/pinch sits naturally near cursor
  const wx = anchor.x - 0.015 * dir;
  const wy = anchor.y + scale * 1.12;

  const pt = (dx: number, dy: number, dz = 0): Vec3 => ({
    x: wx + dx * scale * dir,
    y: wy + dy * scale,
    z: dz,
  });

  // Extension factors per finger: 1 = extended, 0 = curled
  let thumbExt = 1;
  let indexExt = 1;
  let middleExt = 1;
  let ringExt = 1;
  let pinkyExt = 1;
  let pinching = false;

  switch (pose) {
    case 'PINCH':
      pinching = true;
      thumbExt = 0.7;
      indexExt = 0.72;
      middleExt = 0.95;
      ringExt = 0.92;
      pinkyExt = 0.88;
      break;
    case 'FIST':
      thumbExt = 0.12;
      indexExt = 0.14;
      middleExt = 0.12;
      ringExt = 0.12;
      pinkyExt = 0.12;
      break;
    case 'POINT':
      thumbExt = 0.28;
      indexExt = 1.05;
      middleExt = 0.15;
      ringExt = 0.14;
      pinkyExt = 0.14;
      break;
    case 'VICTORY':
      thumbExt = 0.25;
      indexExt = 1.05;
      middleExt = 1.05;
      ringExt = 0.15;
      pinkyExt = 0.15;
      break;
    case 'THUMB_UP':
      thumbExt = 1.15;
      indexExt = 0.14;
      middleExt = 0.14;
      ringExt = 0.14;
      pinkyExt = 0.14;
      break;
    default:
      break;
  }

  const lm: Vec3[] = new Array(21);
  // 0: Wrist
  lm[0] = pt(0, 0, 0);

  // Thumb (1-4)
  if (pinching) {
    lm[1] = pt(-0.26, -0.18, -0.02);
    lm[2] = pt(-0.44, -0.46, -0.03);
    lm[3] = pt(-0.34, -0.78, -0.04);
    lm[4] = pt(-0.18, -1.03, -0.05);
  } else if (pose === 'THUMB_UP') {
    lm[1] = pt(-0.24, -0.22, -0.02);
    lm[2] = pt(-0.36, -0.56, -0.02);
    lm[3] = pt(-0.38, -0.95, -0.02);
    lm[4] = pt(-0.36, -1.36, -0.02);
  } else {
    lm[1] = pt(-0.24, -0.18, -0.02);
    lm[2] = pt(-0.45 * (0.5 + 0.5 * thumbExt), -0.42, -0.02);
    lm[3] = pt(-0.66 * (0.35 + 0.65 * thumbExt), -0.66 * (0.55 + 0.45 * thumbExt), -0.03);
    lm[4] = pt(-0.84 * (0.2 + 0.8 * thumbExt), -0.9 * (0.45 + 0.55 * thumbExt), -0.03);
  }

  // Helper to build a 4-joint finger (MCP, PIP, DIP, TIP)
  const buildFinger = (
    baseIdx: number,
    mcpX: number,
    mcpY: number,
    angle: number,
    length: number,
    ext: number,
    overrideTip?: Vec3
  ): void => {
    const mcp = pt(mcpX, mcpY, 0);
    const dx = Math.sin(angle);
    const dy = -Math.cos(angle);
    const pipDist = length * (0.28 + 0.16 * ext);
    const dipDist = length * (0.14 + 0.54 * ext);
    const tipDist = length * (0.04 + 0.96 * ext);

    const curlY = (1 - ext) * 0.24;
    lm[baseIdx] = mcp;
    lm[baseIdx + 1] = pt(mcpX + dx * pipDist, mcpY + dy * pipDist, -0.01);
    lm[baseIdx + 2] = pt(mcpX + dx * dipDist, mcpY + dy * dipDist + curlY * 0.4, -0.02);
    lm[baseIdx + 3] =
      overrideTip ?? pt(mcpX + dx * tipDist, mcpY + dy * tipDist + curlY, -0.03);
  };

  // Index (5-8)
  const pinchTarget = pinching ? pt(-0.15, -1.06, -0.05) : undefined;
  buildFinger(5, -0.22, -0.66, pose === 'VICTORY' ? -0.22 : -0.1, 0.86, indexExt, pinchTarget);

  // Middle (9-12)
  buildFinger(9, -0.02, -0.72, pose === 'VICTORY' ? 0.18 : 0.0, 0.96, middleExt);

  // Ring (13-16)
  buildFinger(13, 0.18, -0.68, 0.1, 0.88, ringExt);

  // Pinky (17-20)
  buildFinger(17, 0.36, -0.58, 0.22, 0.72, pinkyExt);

  // Align active cursor fingertip / pinch midpoint exactly to `anchor` (1:1 pointer accuracy)
  const refPt = pinching
    ? { x: (lm[4].x + lm[8].x) * 0.5, y: (lm[4].y + lm[8].y) * 0.5 }
    : lm[8];
  const shiftX = anchor.x - refPt.x;
  const shiftY = anchor.y - refPt.y;
  for (let i = 0; i < lm.length; i++) {
    lm[i] = {
      x: lm[i].x + shiftX,
      y: lm[i].y + shiftY,
      z: lm[i].z,
    };
  }

  return lm;
}

export class HandTracker {
  private video: HTMLVideoElement;
  private landmarker: HandLandmarker | null = null;
  /** Single in-flight loader so prewarm and startCamera never load the model twice. */
  private modelPromise: Promise<HandLandmarker> | null = null;
  private stream: MediaStream | null = null;
  private classifier = new GestureClassifier();
  private callbacks: TrackerCallbacks;

  private source: TrackerSource = 'simulator';
  private status: TrackerStatus = 'idle';
  private activeDelegate: 'GPU' | 'CPU' | 'SIM' = 'SIM';
  private maxHands: 1 | 2 = 1;
  private lastVideoTime = -1;
  private cachedCameraHands: TrackedHand[] = [];
  private lastFrameTime = performance.now();
  private fpsSmoothed = 60;
  private inferenceMsSmoothed = 0;

  // Simulator state
  private simPointer: Vec2 = { x: 0.5, y: 0.5 };
  private simMouseDown = false;
  private simRightDown = false;
  private simKeyPose: SimPose | null = null;
  private simDualHand = false;
  private simActive = false;

  private boundPointerMove: (e: PointerEvent) => void;
  private boundPointerDown: (e: PointerEvent) => void;
  private boundPointerUp: (e: PointerEvent) => void;
  private boundKeyDown: (e: KeyboardEvent) => void;
  private boundKeyUp: (e: KeyboardEvent) => void;
  private boundContextMenu: (e: MouseEvent) => void;

  constructor(videoEl: HTMLVideoElement, callbacks: TrackerCallbacks = {}) {
    this.video = videoEl;
    this.callbacks = callbacks;

    this.boundPointerMove = (e) => {
      const w = window.innerWidth || 1;
      const h = window.innerHeight || 1;
      this.simPointer = {
        x: Math.max(0.02, Math.min(0.98, e.clientX / w)),
        y: Math.max(0.02, Math.min(0.98, e.clientY / h)),
      };
      this.simActive = true;
    };

    this.boundPointerDown = (e) => {
      if (this.source !== 'simulator') return;
      // Ignore clicks on HUD controls so standard buttons work normally
      const target = e.target as HTMLElement | null;
      if (target && target.closest('[data-hud-control="true"]')) return;
      if (e.button === 0) this.simMouseDown = true;
      if (e.button === 2) this.simRightDown = true;
      this.simActive = true;
    };

    this.boundPointerUp = (e) => {
      if (e.button === 0) this.simMouseDown = false;
      if (e.button === 2) this.simRightDown = false;
    };

    this.boundContextMenu = (e) => {
      if (this.source === 'simulator') {
        const target = e.target as HTMLElement | null;
        if (!target || !target.closest('[data-hud-control="true"]')) {
          e.preventDefault();
        }
      }
    };

    this.boundKeyDown = (e) => {
      if (this.source !== 'simulator') return;
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const key = e.key.toLowerCase();
      if (key === 'f' || e.code === 'Space') {
        this.simKeyPose = 'FIST';
      } else if (key === 'p') {
        this.simKeyPose = 'POINT';
      } else if (key === 'v') {
        this.simKeyPose = 'VICTORY';
      } else if (key === 't') {
        this.simKeyPose = 'THUMB_UP';
      } else if (key === '2' && !e.repeat) {
        this.simDualHand = !this.simDualHand;
      }
    };

    this.boundKeyUp = (e) => {
      const key = e.key.toLowerCase();
      if (
        (key === 'f' || e.code === 'Space') && this.simKeyPose === 'FIST' ||
        key === 'p' && this.simKeyPose === 'POINT' ||
        key === 'v' && this.simKeyPose === 'VICTORY' ||
        key === 't' && this.simKeyPose === 'THUMB_UP'
      ) {
        this.simKeyPose = null;
      }
    };

    window.addEventListener('pointermove', this.boundPointerMove);
    window.addEventListener('pointerdown', this.boundPointerDown);
    window.addEventListener('pointerup', this.boundPointerUp);
    window.addEventListener('keydown', this.boundKeyDown);
    window.addEventListener('keyup', this.boundKeyUp);
    window.addEventListener('contextmenu', this.boundContextMenu);
    this.prewarmModel();
  }

  /**
   * Load the local WASM + model in the background while the user is still in simulator mode,
   * so clicking "start camera" only has to ask for permission. Failure here is silent and
   * retried by startCamera; it must never surface an error to the user.
   */
  private prewarmModel(): void {
    const run = () => { void this.ensureModelLoaded().catch(() => { /* retry on demand */ }); };
    const idle = (window as unknown as { requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => void }).requestIdleCallback;
    if (typeof idle === 'function') {
      idle(run, { timeout: 2000 });
    } else {
      window.setTimeout(run, 1200);
    }
  }

  public getSource(): TrackerSource {
    return this.source;
  }

  public getStatus(): TrackerStatus {
    return this.status;
  }

  public getDelegate(): 'GPU' | 'CPU' | 'SIM' {
    return this.source === 'camera' ? this.activeDelegate : 'SIM';
  }

  public getMaxHands(): 1 | 2 {
    return this.maxHands;
  }

  public async setMaxHands(count: 1 | 2): Promise<void> {
    if (this.maxHands === count) return;
    this.maxHands = count;
    if (this.landmarker) {
      await this.landmarker.setOptions({ numHands: count });
      this.classifier.reset();
    }
  }

  public isDualSimEnabled(): boolean {
    return this.simDualHand;
  }

  public toggleDualSim(): boolean {
    this.simDualHand = !this.simDualHand;
    return this.simDualHand;
  }

  private setStatus(status: TrackerStatus, message: string): void {
    this.status = status;
    this.callbacks.onStatusChange?.(status, message);
  }

  public enableSimulator(): void {
    this.stopCameraStream();
    this.source = 'simulator';
    this.simActive = true;
    this.classifier.reset();
    this.callbacks.onSourceChange?.('simulator');
    this.setStatus('ready', '虚拟手势模拟器已就绪（移动鼠标控制，左键捏合，F/空格握拳，V剪刀手，2双手机模式）');
  }

  private ensureModelLoaded(): Promise<HandLandmarker> {
    if (this.landmarker) return Promise.resolve(this.landmarker);
    if (this.modelPromise) return this.modelPromise;
    this.modelPromise = this.loadModel().finally(() => { this.modelPromise = null; });
    return this.modelPromise;
  }

  private async loadModel(): Promise<HandLandmarker> {
    // WASM init and model probing are independent — start both at once instead of waiting serially.
    // Local files ship with the app; fall back to CDN only if the local assets are missing.
    const visionPromise = FilesetResolver.forVisionTasks(LOCAL_WASM_PATH)
      .catch(() => FilesetResolver.forVisionTasks(CDN_WASM_PATH));
    const modelUrlPromise = fetch(LOCAL_MODEL_PATH, { method: 'HEAD' })
      .then(res => (res.ok ? LOCAL_MODEL_PATH : CDN_MODEL_PATH))
      .catch(() => CDN_MODEL_PATH);

    const [vision, modelUrl] = await Promise.all([visionPromise, modelUrlPromise]);

    const options = {
      runningMode: 'VIDEO' as const,
      numHands: this.maxHands,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.35,
    };
    // Try GPU first, gracefully fall back to CPU delegate.
    try {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelUrl, delegate: 'GPU' },
        ...options,
      });
      this.activeDelegate = 'GPU';
    } catch {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelUrl, delegate: 'CPU' },
        ...options,
      });
      this.activeDelegate = 'CPU';
    }
    return this.landmarker;
  }

  public async startCamera(): Promise<boolean> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.setStatus('error', '当前浏览器环境不支持摄像头 API，已保留模拟模式。');
      return false;
    }

    // Only `ideal` constraints — a `min` frameRate throws OverconstrainedError on cameras capped below it.
    // Ask for permission and finish model loading in parallel (the model is usually prewarmed already).
    const streamPromise = navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 360 },
        frameRate: { ideal: 60 },
        facingMode: 'user',
      },
      audio: false,
    });
    try {
      this.setStatus('loading', '正在请求摄像头权限...');
      let timer = 0;
      const timeout = new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error('摄像头请求超时，请检查权限或设备是否被占用。')), 12000);
      });
      let stream: MediaStream;
      try {
        [stream] = await Promise.race([
          Promise.all([streamPromise, this.ensureModelLoaded()]),
          timeout,
        ]);
      } finally {
        window.clearTimeout(timer);
      }
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();

      this.source = 'camera';
      this.lastVideoTime = -1;
      this.cachedCameraHands = [];
      this.classifier.reset();
      this.callbacks.onSourceChange?.('camera');
      const modeHint = this.maxHands === 1 ? '单手极速' : '双手追踪';
      this.setStatus(
        'ready',
        `摄像头追踪已上线（${this.activeDelegate} 加速 · ${modeHint} · 640×360 低延迟）`
      );
      return true;
    } catch (err) {
      // If permission resolves after we already failed (timeout / model error),
      // stop that late stream so the camera LED doesn't stay on with no consumer.
      void streamPromise.then(s => s.getTracks().forEach(t => t.stop())).catch(() => {});
      this.stopCameraStream();
      const message =
        err instanceof Error
          ? err.name === 'NotAllowedError'
            ? '摄像头权限被拒绝，可切换至“虚拟手势模拟”继续体验。'
            : err.name === 'NotFoundError'
              ? '未检测到可用摄像头设备，已保持“虚拟手势模拟”模式。'
              : `摄像头启动失败：${err.message}`
          : '摄像头初始化失败。';
      this.setStatus('error', message);
      return false;
    }
  }

  public stopCameraStream(): void {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video.srcObject) {
      this.video.srcObject = null;
    }
  }

  public sampleFrame(now: number): HandFrame {
    const dt = Math.min(0.1, Math.max(0.001, (now - this.lastFrameTime) / 1000));
    this.lastFrameTime = now;
    const instantFps = 1 / dt;
    this.fpsSmoothed = this.fpsSmoothed * 0.9 + instantFps * 0.1;

    const hands: TrackedHand[] = [];

    if (this.source === 'camera' && this.landmarker && this.video.readyState >= 2) {
      const videoTime = this.video.currentTime;
      if (videoTime !== this.lastVideoTime) {
        this.lastVideoTime = videoTime;
        const t0 = performance.now();
        const result = this.landmarker.detectForVideo(this.video, now);
        const elapsed = performance.now() - t0;
        this.inferenceMsSmoothed = this.inferenceMsSmoothed * 0.85 + elapsed * 0.15;

        const detected: TrackedHand[] = [];
        if (result.landmarks && result.landmarks.length > 0) {
          for (let i = 0; i < result.landmarks.length; i++) {
            const rawLm = result.landmarks[i];
            const handednessCat = result.handednesses?.[i]?.[0];
            // Because we mirror the webcam horizontally, MediaPipe's Left/Right label corresponds naturally
            const rawLabel = handednessCat?.categoryName === 'Left' ? 'Right' : 'Left';
            const score = handednessCat?.score ?? 0.95;

            const mirrored: Vec3[] = rawLm.map((p) => ({
              x: 1 - p.x,
              y: p.y,
              z: p.z,
            }));

            detected.push(this.classifier.processHand(mirrored, rawLabel, score, i, now));
          }
        }
        this.cachedCameraHands = detected;
        hands.push(...detected);
      } else {
        // Hold latest tracked pose between 30fps camera frames without re-firing edge events
        for (const h of this.cachedCameraHands) {
          hands.push({
            ...h,
            pinchJustStarted: false,
            pinchJustEnded: false,
          });
        }
      }
    } else if (this.source === 'simulator' && this.simActive) {
      this.inferenceMsSmoothed = this.inferenceMsSmoothed * 0.9 + 0.4 * 0.1;
      const pose: SimPose = this.simMouseDown
        ? 'PINCH'
        : this.simRightDown
          ? 'POINT'
          : this.simKeyPose ?? 'OPEN_PALM';

      const rightLm = buildSimulatedLandmarks(this.simPointer, pose, false);
      hands.push(this.classifier.processHand(rightLm, 'Right', 0.99, 0, now));

      if (this.simDualHand) {
        const mirroredAnchor: Vec2 = {
          x: Math.max(0.05, Math.min(0.95, 1 - this.simPointer.x)),
          y: this.simPointer.y,
        };
        const leftLm = buildSimulatedLandmarks(mirroredAnchor, pose, true);
        hands.push(this.classifier.processHand(leftLm, 'Left', 0.99, 1, now));
      }
    }

    let dualHandDistance: number | null = null;
    let dualHandMidpoint: Vec2 | null = null;
    if (hands.length >= 2) {
      const a = hands[0].palmCenter;
      const b = hands[1].palmCenter;
      dualHandDistance = Math.hypot(a.x - b.x, a.y - b.y);
      dualHandMidpoint = { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
    }

    return {
      timestamp: now,
      dt,
      hands,
      dualHandDistance,
      dualHandMidpoint,
      fps: Math.round(this.fpsSmoothed),
      inferenceMs: Number(this.inferenceMsSmoothed.toFixed(1)),
      source: this.source,
      status: this.status,
    };
  }

  public dispose(): void {
    this.stopCameraStream();
    this.landmarker?.close();
    this.landmarker = null;
    window.removeEventListener('pointermove', this.boundPointerMove);
    window.removeEventListener('pointerdown', this.boundPointerDown);
    window.removeEventListener('pointerup', this.boundPointerUp);
    window.removeEventListener('keydown', this.boundKeyDown);
    window.removeEventListener('keyup', this.boundKeyUp);
    window.removeEventListener('contextmenu', this.boundContextMenu);
  }
}

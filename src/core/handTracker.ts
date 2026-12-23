import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import type { HandFrame, TrackedHand, TrackerSource, TrackerStatus, Vec2, Vec3 } from '../types/hand';
import { GestureClassifier } from './gestureClassifier';
import { CANONICAL_JOINTS } from './handModel';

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

type V3 = [number, number, number];

function vSub(a: V3, b: V3): V3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function vAdd(a: V3, b: V3): V3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function vScale(a: V3, s: number): V3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function vLen(a: V3): number {
  return Math.hypot(a[0], a[1], a[2]);
}
function vNorm(a: V3): V3 {
  const l = vLen(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
function vCross(a: V3, b: V3): V3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function vDot(a: V3, b: V3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function rotateAround(v: V3, axis: V3, angle: number): V3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const k = vCross(axis, v);
  const kd = vDot(axis, v) * (1 - c);
  return [
    v[0] * c + k[0] * s + axis[0] * kd,
    v[1] * c + k[1] * s + axis[1] * kd,
    v[2] * c + k[2] * s + axis[2] * kd,
  ];
}
const canVec = (i: number): V3 => [CANONICAL_JOINTS[i][0], CANONICAL_JOINTS[i][1], CANONICAL_JOINTS[i][2]];

interface SimPoseConfig {
  fingers: number[][];
  spread: number[];
  thumb: number[];
}

function poseConfig(pose: SimPose): SimPoseConfig {
  const relaxed = [0.12, 0.18, 0.12];
  switch (pose) {
    case 'FIST':
      return {
        fingers: [[1.28, 1.5, 1.0], [1.3, 1.5, 1.0], [1.3, 1.5, 1.0], [1.35, 1.55, 1.05]],
        spread: [0, 0, 0, 0],
        thumb: [0.55, 0.75, 0.45],
      };
    case 'POINT':
      return {
        fingers: [[0, 0, 0], [1.28, 1.5, 1.0], [1.3, 1.5, 1.0], [1.35, 1.55, 1.05]],
        spread: [0, 0, 0, 0],
        thumb: [0.55, 0.7, 0.4],
      };
    case 'VICTORY':
      return {
        fingers: [[0, 0, 0], [0, 0, 0], [1.3, 1.5, 1.0], [1.35, 1.55, 1.05]],
        spread: [0.22, -0.2, 0, 0],
        thumb: [0.55, 0.7, 0.4],
      };
    case 'THUMB_UP':
      return {
        fingers: [[1.28, 1.5, 1.0], [1.3, 1.5, 1.0], [1.3, 1.5, 1.0], [1.35, 1.55, 1.05]],
        spread: [0, 0, 0, 0],
        thumb: [0, 0, 0],
      };
    case 'PINCH':
      return {
        fingers: [[0, 0, 0], relaxed.slice(0, 3), relaxed.slice(0, 3), relaxed.slice(0, 3)],
        spread: [0, 0, 0, 0],
        thumb: [0, 0, 0],
      };
    default:
      return {
        fingers: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        spread: [0, 0, 0, 0],
        thumb: [0, 0, 0],
      };
  }
}

/**
 * Generates a realistic 21-landmark synthetic hand using forward kinematics on the
 * canonical hand rig (real 3D joint curls + pinch IK), so the GPU point-cloud hand
 * behaves in simulator mode exactly like a camera-tracked hand.
 */
export function buildSimulatedLandmarks(
  anchor: Vec2,
  pose: SimPose,
  flipX = false,
  aspect = 0.7
): Vec3[] {
  const dir = flipX ? -1 : 1;
  // Wide-but-short (phone landscape) viewports get a slightly larger synthetic hand so it stays readable.
  const S = 0.26 * (aspect < 0.8 ? 1.35 : 1);
  const cfg = poseConfig(pose);
  const p: V3[] = CANONICAL_JOINTS.map((j) => [j[0], j[1], j[2]]);

  // Finger chains: index, middle, ring, pinky
  const fingerJoints: Array<[number, number, number, number]> = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
  ];
  for (let f = 0; f < 4; f++) {
    const joints = fingerJoints[f];
    const curls = cfg.fingers[f];
    const spread = cfg.spread[f];
    let cur: V3 = canVec(joints[0]);
    for (let k = 0; k < 3; k++) {
      let d: V3 = vNorm(vSub(canVec(joints[k + 1]), canVec(joints[k])));
      if (spread !== 0) d = rotateAround(d, [0, 0, 1], spread);
      const total = curls[0] + (k >= 1 ? curls[1] : 0) + (k >= 2 ? curls[2] : 0);
      d = rotateAround(d, [1, 0, 0], total);
      const len = vLen(vSub(canVec(joints[k + 1]), canVec(joints[k])));
      cur = vAdd(cur, vScale(d, len));
      p[joints[k + 1]] = [cur[0], cur[1], cur[2]];
    }
  }

  // Thumb
  if (pose === 'THUMB_UP') {
    // Thumb rises along the radial side of the closed hand
    p[1] = [-0.15, 0.09, 0.018];
    p[2] = [-0.25, 0.205, 0.026];
    p[3] = [-0.295, 0.345, 0.03];
    p[4] = [-0.305, 0.475, 0.032];
  } else if (pose === 'PINCH') {
    const T: V3 = [-0.235, 0.45, 0.13];
    const solveElbow = (root: V3, l1: number, l2: number, poleHint: V3): V3 => {
      let d = vSub(T, root);
      let D = vLen(d);
      D = Math.max(Math.abs(l1 - l2) + 0.01, Math.min(l1 + l2 - 0.004, D));
      d = vNorm(d);
      const pole = vNorm(vSub(poleHint, vScale(d, vDot(poleHint, d))));
      const cosA = Math.max(-1, Math.min(1, (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D)));
      const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
      return vAdd(root, vAdd(vScale(d, l1 * cosA), vScale(pole, l1 * sinA)));
    };
    // Index: MCP(5) fixed -> solve PIP(6), then DIP(7) & tip(8) toward T
    {
      const root = p[5];
      const l1 = vLen(vSub(canVec(6), canVec(5)));
      const l2a = vLen(vSub(canVec(7), canVec(6)));
      const l2b = vLen(vSub(canVec(8), canVec(7)));
      const l2 = l2a + l2b;
      const elbow = solveElbow(root, l1, l2, [0.35, -0.1, 1]);
      let d = vSub(T, root);
      const D = Math.max(Math.abs(l1 - l2) + 0.01, Math.min(l1 + l2 - 0.004, vLen(d)));
      d = vNorm(d);
      const tip = vAdd(root, vScale(d, D));
      const segA = l2a / l2;
      p[6] = elbow;
      p[7] = [
        elbow[0] + (tip[0] - elbow[0]) * segA,
        elbow[1] + (tip[1] - elbow[1]) * segA,
        elbow[2] + (tip[2] - elbow[2]) * segA,
      ];
      p[8] = tip;
    }
    // Thumb: MCP(2) fixed -> solve IP(3) & tip(4) toward T
    {
      const root = p[2];
      const l1 = vLen(vSub(canVec(3), canVec(2)));
      const l2 = vLen(vSub(canVec(4), canVec(3)));
      const elbow = solveElbow(root, l1, l2, [0.7, 0.5, 0.8]);
      let d = vSub(T, root);
      const D = Math.max(Math.abs(l1 - l2) + 0.01, Math.min(l1 + l2 - 0.004, vLen(d)));
      d = vNorm(d);
      p[3] = elbow;
      p[4] = vAdd(root, vScale(d, D));
    }
  } else {
    const joints: [number, number, number, number] = [1, 2, 3, 4];
    const curls = cfg.thumb;
    const baseDir = vNorm(vSub(canVec(2), canVec(1)));
    const axis = vNorm(vCross([0, 0, 1], baseDir));
    let cur: V3 = canVec(1);
    for (let k = 0; k < 3; k++) {
      let d: V3 = vNorm(vSub(canVec(joints[k + 1]), canVec(joints[k])));
      const total = curls[0] + (k >= 1 ? curls[1] : 0) + (k >= 2 ? curls[2] : 0);
      d = rotateAround(d, axis, total);
      const len = vLen(vSub(canVec(joints[k + 1]), canVec(joints[k])));
      cur = vAdd(cur, vScale(d, len));
      p[joints[k + 1]] = [cur[0], cur[1], cur[2]];
    }
  }

  // Canonical -> normalized image coordinates (screen-correct aspect)
  let lms: Vec3[] = p.map((j) => ({
    x: j[0] * S * aspect * dir + 0.5,
    y: 1 - (j[1] * S + 0.5),
    z: -j[2] * S * aspect,
  }));

  // Align active cursor target exactly to `anchor` (1:1 pointer accuracy)
  const pinching = pose === 'PINCH';
  const ref = pinching
    ? { x: (lms[4].x + lms[8].x) * 0.5, y: (lms[4].y + lms[8].y) * 0.5 }
    : { x: lms[8].x, y: lms[8].y };
  const shiftX = anchor.x - ref.x;
  const shiftY = anchor.y - ref.y;
  lms = lms.map((pt) => ({ x: pt.x + shiftX, y: pt.y + shiftY, z: pt.z }));
  return lms;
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
  private boundPointerCancel: () => void;
  private boundKeyDown: (e: KeyboardEvent) => void;
  private boundKeyUp: (e: KeyboardEvent) => void;
  private boundContextMenu: (e: MouseEvent) => void;

  constructor(videoEl: HTMLVideoElement, callbacks: TrackerCallbacks = {}) {
    this.video = videoEl;
    this.callbacks = callbacks;

    this.boundPointerMove = (e) => {
      if (e.pointerType === 'touch') {
        // Touching / sliding on HUD controls should not drag the simulated hand along.
        const touchTarget = e.target as HTMLElement | null;
        if (touchTarget && touchTarget.closest('[data-hud-control="true"]')) return;
      }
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

    // Touch gestures are frequently interrupted by the browser (notification shade, edge swipe, etc.).
    this.boundPointerCancel = () => {
      this.simMouseDown = false;
      this.simRightDown = false;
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
    window.addEventListener('pointercancel', this.boundPointerCancel);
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
    const coarse = typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
    this.setStatus(
      'ready',
      coarse
        ? '虚拟手势模拟已就绪（触摸拖动移动手掌，按住捏合；点击顶部按钮可开启摄像头）'
        : '虚拟手势模拟器已就绪（移动鼠标控制，左键捏合，F/空格握拳，V剪刀手，2双手机模式）'
    );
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
      const message =
        typeof window.isSecureContext === 'boolean' && !window.isSecureContext
          ? '手机浏览器需通过 HTTPS（或 localhost）访问才能启用摄像头，已保留模拟模式。'
          : '当前浏览器环境不支持摄像头 API，已保留模拟模式。';
      this.setStatus('error', message);
      return false;
    }

    // Only `ideal` constraints — a `min` frameRate throws OverconstrainedError on cameras capped below it.
    // Some mobile browsers still reject the richer set, so retry once with a minimal front-camera request.
    const requestStream = async (): Promise<MediaStream> => {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 640 },
            height: { ideal: 360 },
            frameRate: { ideal: 60 },
            facingMode: 'user',
          },
          audio: false,
        });
      } catch (err) {
        const name = err instanceof Error ? err.name : '';
        if (name === 'OverconstrainedError' || name === 'TypeError' || name === 'NotSupportedError') {
          return navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user' },
            audio: false,
          });
        }
        throw err;
      }
    };
    // Ask for permission and finish model loading in parallel (the model is usually prewarmed already).
    const streamPromise = requestStream();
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

      const aspect = (window.innerHeight || 900) / (window.innerWidth || 1600);
      const rightLm = buildSimulatedLandmarks(this.simPointer, pose, false, aspect);
      hands.push(this.classifier.processHand(rightLm, 'Right', 0.99, 0, now));

      if (this.simDualHand) {
        const mirroredAnchor: Vec2 = {
          x: Math.max(0.05, Math.min(0.95, 1 - this.simPointer.x)),
          y: this.simPointer.y,
        };
        const leftLm = buildSimulatedLandmarks(mirroredAnchor, pose, true, aspect);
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
    window.removeEventListener('pointercancel', this.boundPointerCancel);
    window.removeEventListener('keydown', this.boundKeyDown);
    window.removeEventListener('keyup', this.boundKeyUp);
    window.removeEventListener('contextmenu', this.boundContextMenu);
  }
}

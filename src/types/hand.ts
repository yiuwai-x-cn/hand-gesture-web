export interface Vec2 {
  x: number;
  y: number;
}

export interface Vec3 extends Vec2 {
  z: number;
}

export type GestureType =
  | 'OPEN_PALM'
  | 'PINCH'
  | 'FIST'
  | 'POINT'
  | 'VICTORY'
  | 'THUMB_UP'
  | 'UNKNOWN';

export interface GestureInfo {
  type: GestureType;
  code: string;
  label: string;
  color: string;
}

export const GESTURE_META: Record<GestureType, GestureInfo> = {
  OPEN_PALM: {
    type: 'OPEN_PALM',
    code: 'PALM',
    label: '张开手掌',
    color: '#00f0ff',
  },
  PINCH: {
    type: 'PINCH',
    code: 'PINCH',
    label: '精准捏合',
    color: '#00ff9d',
  },
  FIST: {
    type: 'FIST',
    code: 'FIST',
    label: '紧握拳头',
    color: '#ff3366',
  },
  POINT: {
    type: 'POINT',
    code: 'POINT',
    label: '食指指向',
    color: '#ffb800',
  },
  VICTORY: {
    type: 'VICTORY',
    code: 'PEACE',
    label: '剪刀手',
    color: '#c084fc',
  },
  THUMB_UP: {
    type: 'THUMB_UP',
    code: 'OKAY',
    label: '竖起大拇指',
    color: '#38bdf8',
  },
  UNKNOWN: {
    type: 'UNKNOWN',
    code: 'SCAN',
    label: '扫描中',
    color: '#64748b',
  },
};

export interface TrackedHand {
  id: number;
  trackingId: number;
  handedness: 'Left' | 'Right';
  score: number;
  landmarks: Vec3[];
  cursor: Vec2;
  palmCenter: Vec2;
  indexTip: Vec2;
  thumbTip: Vec2;
  velocity: Vec2;
  /** Normalised palm motion; pixel gestures use cursor instead. */
  palmVelocity: Vec2;
  /** Scaled hand pose: four fingers + thumb curl. */
  fingerCurls: [number, number, number, number, number];
  gesture: GestureType;
  gestureConfidence: number;
  isPinching: boolean;
  pinchJustStarted: boolean;
  pinchJustEnded: boolean;
  pinchStrength: number;
  openness: number;
  handScale: number;
  rollAngle: number;
}

export type TrackerSource = 'camera' | 'simulator';
export type TrackerStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface HandFrame {
  timestamp: number;
  dt: number;
  hands: TrackedHand[];
  /** Other modules receive held tracking IDs on unchanged video frames. */
  held: TrackedHand[];
  dualHandDistance: number | null;
  dualHandMidpoint: Vec2 | null;
  fps: number;
  inferenceFps: number;
  inferenceMs: number;
  source: TrackerSource;
  status: TrackerStatus;
}

export interface GestureGuideItem {
  gesture: string;
  action: string;
}

export interface StageNotice {
  title: string;
  detail: string;
  tone?: 'info' | 'success' | 'warn';
}

export interface TelemetryItem {
  label: string;
  value: string;
}

export interface ExperimentModule {
  readonly id: string;
  readonly code: string;
  readonly title: string;
  readonly subtitle: string;
  mount(container: HTMLElement): void;
  unmount(): void;
  update(frame: HandFrame): void;
  /** Acknowledge a real user commit, after resolving active holds. */
  resetGesture?(): void;
  /** Draw only for tracked palms present in this frame; stale IDs stay hidden. */
  inspectPalm?(trackingId: number): unknown;
  inspectHand?(trackingId: number): { color: string; state: 'idle' | 'ready' | 'engaged' | 'denied'; action: string };
  describeContext?(): string;
  onCanvasBackdrop?(visible: boolean): void;
  resize(width: number, height: number): void;
  getGuide(): GestureGuideItem[];
  getTelemetry(): TelemetryItem[];
  getCurrentLine?(): string;
  getNotice?(): StageNotice | null;
}

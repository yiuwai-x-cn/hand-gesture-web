import type { GestureType, TrackedHand, Vec2, Vec3 } from '../types/hand';

interface HandMemory {
  landmarks: Vec3[];
  cursor: Vec2;
  prevCursor: Vec2;
  wasPinching: boolean;
  lastGesture: GestureType;
  candidateGesture: GestureType;
  candidateFrames: number;
  lastTimestamp: number;
}

const PINCH_START_RATIO = 0.5;
const PINCH_END_RATIO = 0.64;
const GESTURE_STABLE_FRAMES = 2;
const EDGE_MARGIN = 0.07;

function expandActiveRange(v: number): number {
  return clamp((v - EDGE_MARGIN) / (1 - EDGE_MARGIN * 2), 0, 1);
}

function dist2D(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function adaptiveSmooth(prev: number, next: number, speed: number): number {
  // Snappy responsiveness while still filtering micro-jitter
  const alpha = clamp(0.48 + speed * 7.5, 0.48, 0.94);
  return prev + (next - prev) * alpha;
}

function isFingerExtended(
  lm: Vec3[],
  mcpIdx: number,
  pipIdx: number,
  tipIdx: number
): boolean {
  const wrist = lm[0];
  const mcp = lm[mcpIdx];
  const pip = lm[pipIdx];
  const tip = lm[tipIdx];

  const tipToWrist = dist2D(tip, wrist);
  const pipToWrist = dist2D(pip, wrist);
  const mcpToWrist = dist2D(mcp, wrist);

  // Extended if tip is noticeably further from wrist than PIP and MCP
  return tipToWrist > pipToWrist * 1.08 && tipToWrist > mcpToWrist * 1.25;
}

function isThumbExtended(lm: Vec3[], handScale: number): boolean {
  const thumbTip = lm[4];
  const thumbMcp = lm[2];
  const indexMcp = lm[5];
  const pinkyMcp = lm[17];

  const tipToIndexMcp = dist2D(thumbTip, indexMcp);
  const tipToPinkyMcp = dist2D(thumbTip, pinkyMcp);
  const mcpToPinkyMcp = dist2D(thumbMcp, pinkyMcp);

  return tipToIndexMcp > handScale * 0.42 && tipToPinkyMcp > mcpToPinkyMcp * 1.05;
}

export class GestureClassifier {
  private memories = new Map<string, HandMemory>();

  public reset(): void {
    this.memories.clear();
  }

  public processHand(
    rawLandmarks: Vec3[],
    handedness: 'Left' | 'Right',
    score: number,
    slotIndex: number,
    timestamp: number
  ): TrackedHand {
    const key = `${handedness}-${slotIndex}`;
    const prev = this.memories.get(key);

    // 1. Adaptive landmark smoothing
    let smoothed: Vec3[];
    if (prev && timestamp - prev.lastTimestamp < 450 && prev.landmarks.length === rawLandmarks.length) {
      smoothed = rawLandmarks.map((pt, i) => {
        const old = prev.landmarks[i];
        const speed = Math.hypot(pt.x - old.x, pt.y - old.y);
        return {
          x: adaptiveSmooth(old.x, pt.x, speed),
          y: adaptiveSmooth(old.y, pt.y, speed),
          z: adaptiveSmooth(old.z, pt.z, speed),
        };
      });
    } else {
      smoothed = rawLandmarks.map((pt) => ({ ...pt }));
    }

    // 2. Scale-invariant geometry
    const wrist = smoothed[0];
    const indexMcp = smoothed[5];
    const middleMcp = smoothed[9];
    const ringMcp = smoothed[13];
    const pinkyMcp = smoothed[17];
    const thumbTip = smoothed[4];
    const indexTip = smoothed[8];

    const handScale = Math.max(0.04, dist2D(wrist, middleMcp));

    const palmCenter: Vec2 = {
      x: (wrist.x + indexMcp.x + middleMcp.x + ringMcp.x + pinkyMcp.x) / 5,
      y: (wrist.y + indexMcp.y + middleMcp.y + ringMcp.y + pinkyMcp.y) / 5,
    };

    // 3. Individual finger extension states (compute before pinch so tight FIST never misfires as PINCH)
    const thumbExt = isThumbExtended(smoothed, handScale);
    const indexExt = isFingerExtended(smoothed, 5, 6, 8);
    const middleExt = isFingerExtended(smoothed, 9, 10, 12);
    const ringExt = isFingerExtended(smoothed, 13, 14, 16);
    const pinkyExt = isFingerExtended(smoothed, 17, 18, 20);

    // Openness metric (0 = tight fist, 1 = wide open palm)
    const fingerTipIndices = [4, 8, 12, 16, 20];
    let avgTipDist = 0;
    for (const idx of fingerTipIndices) {
      avgTipDist += dist2D(smoothed[idx], palmCenter) / handScale;
    }
    avgTipDist /= fingerTipIndices.length;
    const openness = clamp((avgTipDist - 0.55) / 1.05, 0, 1);

    const allFourCurled = !indexExt && !middleExt && !ringExt && !pinkyExt;

    // 4. Pinch detection with hysteresis (disabled during a closed fist)
    const pinchDist = dist2D(thumbTip, indexTip);
    const pinchRatio = pinchDist / handScale;
    const wasPinching = prev?.wasPinching ?? false;
    const rawPinchClose = wasPinching
      ? pinchRatio < PINCH_END_RATIO
      : pinchRatio < PINCH_START_RATIO;
    const isPinching = !allFourCurled && rawPinchClose;

    const pinchStrength = allFourCurled ? 0 : clamp(1 - (pinchRatio - 0.2) / 0.65, 0, 1);

    // 5. Raw gesture classification
    let rawGesture: GestureType = 'UNKNOWN';
    let confidence = 0.65;

    if (
      thumbExt &&
      allFourCurled &&
      thumbTip.y < wrist.y - handScale * 0.25
    ) {
      rawGesture = 'THUMB_UP';
      confidence = 0.9;
    } else if (allFourCurled) {
      rawGesture = 'FIST';
      confidence = clamp(0.8 + (1 - openness) * 0.18, 0.8, 0.99);
    } else if (isPinching) {
      rawGesture = 'PINCH';
      confidence = clamp(0.75 + pinchStrength * 0.24, 0.75, 0.99);
    } else if (indexExt && middleExt && ringExt && pinkyExt && thumbExt) {
      rawGesture = 'OPEN_PALM';
      confidence = clamp(0.75 + openness * 0.24, 0.75, 0.99);
    } else if (indexExt && middleExt && !ringExt && !pinkyExt) {
      rawGesture = 'VICTORY';
      confidence = 0.92;
    } else if (indexExt && !middleExt && !ringExt && !pinkyExt) {
      rawGesture = 'POINT';
      confidence = 0.9;
    } else if (indexExt && middleExt && ringExt && pinkyExt) {
      rawGesture = 'OPEN_PALM';
      confidence = 0.84;
    }

    // 6. Temporal stability filter (pinch responds immediately for crisp UI feel)
    let stableGesture = rawGesture;
    let candidateGesture = rawGesture;
    let candidateFrames = 1;

    if (rawGesture === 'PINCH') {
      stableGesture = 'PINCH';
    } else if (prev) {
      if (rawGesture === prev.lastGesture) {
        stableGesture = rawGesture;
        candidateGesture = rawGesture;
        candidateFrames = GESTURE_STABLE_FRAMES;
      } else if (rawGesture === prev.candidateGesture) {
        candidateFrames = prev.candidateFrames + 1;
        stableGesture = candidateFrames >= GESTURE_STABLE_FRAMES ? rawGesture : prev.lastGesture;
      } else {
        stableGesture = prev.lastGesture;
        candidateGesture = rawGesture;
        candidateFrames = 1;
      }
    }

    // 7. Primary cursor point: midpoint between thumb & index when pinching/approaching pinch,
    //    blending smoothly to index fingertip when pointing/open.
    const pinchMid: Vec2 = {
      x: (thumbTip.x + indexTip.x) * 0.5,
      y: (thumbTip.y + indexTip.y) * 0.5,
    };
    const blendToPinch = isPinching ? 0.85 : pinchStrength * 0.45;
    const rawCursor: Vec2 = {
      x: expandActiveRange(indexTip.x * (1 - blendToPinch) + pinchMid.x * blendToPinch),
      y: expandActiveRange(indexTip.y * (1 - blendToPinch) + pinchMid.y * blendToPinch),
    };

    const prevCursor = prev ? prev.cursor : rawCursor;
    const cursorSpeed = dist2D(prevCursor, rawCursor);
    const cursor: Vec2 = prev
      ? {
          x: adaptiveSmooth(prevCursor.x, rawCursor.x, cursorSpeed),
          y: adaptiveSmooth(prevCursor.y, rawCursor.y, cursorSpeed),
        }
      : { ...rawCursor };

    const dtSec = prev ? Math.max(0.008, (timestamp - prev.lastTimestamp) / 1000) : 0.016;
    const velocity: Vec2 = {
      x: (cursor.x - prevCursor.x) / dtSec,
      y: (cursor.y - prevCursor.y) / dtSec,
    };

    // Roll angle of the hand (from index MCP to pinky MCP)
    const rollAngle = Math.atan2(pinkyMcp.y - indexMcp.y, pinkyMcp.x - indexMcp.x);

    this.memories.set(key, {
      landmarks: smoothed,
      cursor,
      prevCursor,
      wasPinching: isPinching,
      lastGesture: stableGesture,
      candidateGesture,
      candidateFrames,
      lastTimestamp: timestamp,
    });

    return {
      id: slotIndex,
      handedness,
      score,
      landmarks: smoothed,
      cursor,
      palmCenter,
      indexTip: { x: indexTip.x, y: indexTip.y },
      thumbTip: { x: thumbTip.x, y: thumbTip.y },
      velocity,
      gesture: stableGesture,
      gestureConfidence: confidence,
      isPinching,
      pinchJustStarted: isPinching && !wasPinching,
      pinchJustEnded: !isPinching && wasPinching,
      pinchStrength,
      openness,
      handScale,
      rollAngle,
    };
  }
}

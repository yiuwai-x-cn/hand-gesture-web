import type { GestureType, TrackedHand, Vec2, Vec3 } from '../types/hand';
import { APPROACH_RATIO, GAUGE_WIDTH, analyzeHand, clamp, norm } from './handGeometry';

export const SEMANTIC_HOLD_MS = 150;
export const REACQUIRE_GRACE_MS = 280;
export const PINCH_START_RATIO = 0.52 * APPROACH_RATIO;
export const PINCH_END_RATIO = 0.70 * APPROACH_RATIO;

export function expandActiveRange(v: number): number {
  return clamp((v - 0.07) / 0.86, 0, 1);
}

/** Hysteresis based on visible separation of the pads and the current hand shape. */
export function pinchEvidence(lm: Vec3[], held = false): { close: boolean; strength: number; valid: boolean } {
  const pose = analyzeHand(lm);
  const length = Math.max(0.035, norm(lm[0], lm[9]));
  const ratio = norm(lm[4], lm[8]) / length * GAUGE_WIDTH;
  const valid = pose.curls[1] > 0.14 && !(pose.curls[1] > 0.74 && pose.curls[2] > 0.72 && pose.curls[3] > 0.7 && pose.curls[4] > 0.64);
  const close = valid && ratio < (held ? PINCH_END_RATIO : PINCH_START_RATIO);
  return { close, strength: valid ? clamp(pose.pinchStrength, 0, 1) : 0, valid };
}

/** Hide no-op/inverted blips on release. The action module commits using actual displacement. */
export function padsStillHeld(prev: Vec3[], next: Vec3[], evidence: { close: boolean; valid: boolean }): boolean {
  if (!evidence.close) return false;
  const raw = pinchEvidence(prev);
  if (!raw.close) return false;
  const length = Math.max(0.035, norm(next[0], next[9]));
  const oldAxis = { x: prev[8].x - prev[4].x, y: prev[8].y - prev[4].y };
  const delta = { x: (next[8].x - prev[8].x) - (next[4].x - prev[4].x), y: (next[8].y - prev[8].y) - (next[4].y - prev[4].y) };
  const gap = Math.hypot(oldAxis.x + delta.x, oldAxis.y + delta.y);
  const maxGap = Math.max(length * 0.23, Math.hypot(oldAxis.x, oldAxis.y));
  const angle = Math.atan2(delta.y, delta.x) - Math.atan2(oldAxis.y, oldAxis.x);
  const drift = Math.abs(Math.atan2(Math.sin(angle), Math.cos(angle)));
  return gap <= maxGap && drift <= 0.8 && norm(prev[4], next[4]) < length * 0.58;
}

export interface HandSample {
  lm: Vec3[];
  key: number;
  candidate: GestureType;
  pinching: boolean;
  cursor: Vec2;
  palmCenter: Vec2;
  score: number;
  confidence: number;
  dtSec: number;
  previousCursor: Vec2;
  previousPalm: Vec2;
  previousIndexTip: Vec2;
  justStarted: boolean;
  justEnded: boolean;
}

interface RawMemory {
  lm: Vec3[];
  cursor: Vec2;
  palm: Vec2;
  pinching: boolean;
  gesture: GestureType;
  candidate: GestureType;
  candidateSince: number;
  lastSeen: number;
  lastUpdate: number;
  justStarted: boolean;
  justEnded: boolean;
  key: number;
}

export class GestureClassifier {
  private memories = new Map<number, RawMemory>();

  public reset(): void {
    this.memories.clear();
  }

  public clearHeld(): void { this.memories.clear(); }

  public lookup(key: number): RawMemory | undefined { return this.memories.get(key); }

  public setPinch(key: string, down: boolean): void {
    const m = this.memories.get(Number(key));
    if (!m) return;
    if (down) { m.pinching = true; m.justStarted = true; m.justEnded = false; m.gesture = 'PINCH'; }
    else if (m.pinching) { m.pinching = false; m.justStarted = false; m.justEnded = true; m.gesture = 'OPEN_PALM'; }
  }

  public expire(timestamp: number): void {
    for (const [k, m] of this.memories) if (timestamp - m.lastSeen > REACQUIRE_GRACE_MS) this.memories.delete(k);
  }

  /** Associate unseen tracks by geometry, not the detector's array slot or handedness label. */
  public recognize(lm: Vec3[], timestamp: number, videoTime: number): number {
    const center = lm[9];
    const wrist = lm[0];
    const width = Math.max(0.04, norm(lm[5], lm[17]));
    const side = analyzeHand(lm).handedness;
    let best: RawMemory | null = null;
    let bestScore = 1.48;
    for (const m of this.memories.values()) {
      if (m.lastUpdate >= videoTime || timestamp - m.lastSeen > REACQUIRE_GRACE_MS) continue;
      const cost = norm(center, m.lm[9]) / width + norm(wrist, m.lm[0]) / width * 0.35 + (analyzeHand(m.lm).handedness === side ? 0 : 0.22);
      if (cost < bestScore) {
        best = m;
        bestScore = cost;
      }
    }
    if (best) return best.key;
    let candidate = 1;
    while (this.memories.has(candidate)) candidate++;
    return candidate;
  }

  public processHand(raw: Vec3[], handedness: 'Left' | 'Right', score: number, slotIndex: number, timestamp: number, videoTime: number, key: number): TrackedHand {
    const prev = this.memories.get(key);
    const alive = !!prev && timestamp - prev.lastSeen < REACQUIRE_GRACE_MS;
    const evidence = pinchEvidence(raw, alive && prev.pinching);
    let pinching = evidence.close;
    if (alive && prev.pinching && !pinching && pinchEvidence(raw).close && padsStillHeld(prev.lm, raw, evidence)) pinching = true;

    // Raw, unsmoothed points are the source for pad contact; smoothing is a separate display layer.
    let smoothed: Vec3[];
    if (!alive || pinching || pinchEvidence(raw).strength > 0.48) {
      smoothed = raw.map(p => ({ ...p }));
    } else {
      smoothed = raw.map((p, i) => {
        const old = prev.lm[i];
        const speed = norm(p, old) / Math.max(0.035, norm(raw[0], raw[9])) * 25;
        const alpha = clamp(0.38 + speed * 0.16, 0.38, 0.94);
        return { x: old.x + (p.x - old.x) * alpha, y: old.y + (p.y - old.y) * alpha, z: old.z + (p.z - old.z) * alpha };
      });
    }

    const pose = analyzeHand(smoothed);
    const wrist = smoothed[0];
    const middleMcp = smoothed[9];
    const scale = Math.max(0.04, norm(wrist, middleMcp));
    const palmCenter = pose.palmCenter;
    const ext = [5, 9, 13, 17].map(j =>
      norm(smoothed[j + 3], wrist) > norm(smoothed[j + 2], wrist) * 1.08 && norm(smoothed[j + 3], wrist) > norm(smoothed[j], wrist) * 1.25);
    const allFourCurled = !ext.some(Boolean);
    const dx = wrist.x - smoothed[5].x, dy = wrist.y - smoothed[5].y;
    const dl = Math.max(1e-6, Math.hypot(dx, dy));
    const thumbExt = pose.curls[0] < 0.35 && norm(smoothed[4], smoothed[5]) > scale * 0.42 && norm(smoothed[4], smoothed[17]) > norm(smoothed[2], smoothed[17]) * 1.05;
    const up = (smoothed[4].x - wrist.x) * (dx / dl) + (smoothed[4].y - wrist.y) * (dy / dl);

    let rawGesture: GestureType = 'UNKNOWN';
    if (thumbExt && allFourCurled && up > scale * 0.25) rawGesture = 'THUMB_UP';
    else if (allFourCurled) rawGesture = 'FIST';
    else if (pinching) rawGesture = 'PINCH';
    else if (ext.every(Boolean) && thumbExt) rawGesture = 'OPEN_PALM';
    else if (ext.every(Boolean) && pose.curls[0] > 0.35) rawGesture = 'OPEN_PALM';
    else if (ext[0] && ext[1] && !ext[2] && !ext[3] && pose.curls[0] > 0.35 && pose.curls[4] > 0.30 && pose.curls[2] > 0.26) rawGesture = 'VICTORY';
    else if (ext[0] && !ext[1] && !ext[2] && !ext[3] && pose.curls[2] > 0.22 && pose.curls[3] > 0.22 && pose.curls[4] > 0.22) rawGesture = 'POINT';

    let stableGesture: GestureType = prev?.gesture ?? rawGesture;
    let candidate = prev?.candidate ?? rawGesture;
    let candidateSince = prev?.candidateSince ?? timestamp;
    if (!prev || rawGesture !== candidate) {
      candidate = rawGesture;
      candidateSince = timestamp;
    }
    if (rawGesture === 'PINCH') stableGesture = 'PINCH';
    else if (prev?.gesture === 'PINCH') stableGesture = rawGesture; // unlatch immediately; holds still have their own exit edge
    else if (timestamp - candidateSince >= SEMANTIC_HOLD_MS) stableGesture = rawGesture;

    const tip = smoothed[8];
    const pinchMid = { x: (smoothed[4].x + tip.x) * 0.5, y: (smoothed[4].y + tip.y) * 0.5 };
    const activeBlend = pinching ? 0.96 : pose.pinchStrength > 0.5 && !allFourCurled ? 0.14 : 0;
    const rawCursor = {
      x: expandActiveRange(tip.x * (1 - activeBlend) + pinchMid.x * activeBlend),
      y: expandActiveRange(tip.y * (1 - activeBlend) + pinchMid.y * activeBlend),
    };
    const previousCursor = alive ? prev.cursor : rawCursor;
    const cursorSpeed = norm(rawCursor, previousCursor);
    const alpha = pinching ? 0.96 : clamp(0.46 + cursorSpeed * 9, 0.46, 0.94);
    const cursor = { x: previousCursor.x + (rawCursor.x - previousCursor.x) * alpha, y: previousCursor.y + (rawCursor.y - previousCursor.y) * alpha };
    const dtSec = alive ? Math.max(0.008, (timestamp - prev.lastSeen) / 1000) : 0.016;
    const previousPalm = alive ? prev.palm : palmCenter;
    const justStarted = pinching && !(alive && prev.pinching);
    const justEnded = !pinching && alive && prev.pinching;
    const next: RawMemory = {
      lm: smoothed, cursor, palm: palmCenter, pinching, gesture: stableGesture, candidate, candidateSince,
      lastSeen: timestamp, lastUpdate: videoTime, justStarted, justEnded, key,
    };
    this.memories.set(key, next);
    return this.project(slotIndex, next, score, dtSec, previousCursor, previousPalm, handedness);
  }

  private project(slotIndex: number, m: RawMemory, score: number, dtSec: number, previousCursor: Vec2, previousPalm: Vec2, reportedSide?: string): TrackedHand {
    const lm = m.lm;
    const pose = analyzeHand(lm);
    const strength = pinchEvidence(lm).strength;
    const side = reportedSide === 'Left' || reportedSide === 'Right' ? reportedSide : pose.handedness;
    return {
      id: slotIndex, trackingId: m.key, handedness: side, score,
      landmarks: lm, cursor: m.cursor, palmCenter: pose.palmCenter,
      indexTip: { x: lm[8].x, y: lm[8].y }, thumbTip: { x: lm[4].x, y: lm[4].y },
      velocity: { x: (m.cursor.x - previousCursor.x) / dtSec, y: (m.cursor.y - previousCursor.y) / dtSec },
      palmVelocity: { x: (pose.palmCenter.x - previousPalm.x) / dtSec, y: (pose.palmCenter.y - previousPalm.y) / dtSec },
      fingerCurls: pose.curls,
      gesture: m.gesture,
      gestureConfidence: m.gesture === 'UNKNOWN' ? 0.45 : clamp(0.78 + (1 - pose.openness) * 0.12 + strength * 0.08, 0, 0.98),
      isPinching: m.pinching, pinchJustStarted: m.justStarted, pinchJustEnded: m.justEnded,
      pinchStrength: strength, openness: pose.openness, handScale: Math.max(0.04, norm(lm[0], lm[9])),
      rollAngle: Math.atan2(lm[17].y - lm[5].y, lm[17].x - lm[5].x),
    };
  }

  /** Held poses are copies of the latest observation, not another full inference. */
  public heldHands(dtSec: number): TrackedHand[] {
    return [...this.memories.values()].map((m, i) => this.project(i, m, 0.99, dtSec, m.cursor, m.palm));
  }
}

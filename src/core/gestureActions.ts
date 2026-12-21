export interface HoldState {
  active: boolean;
  /** Wall time at which contact was observed, not when the contact was confirmed. */
  since: number;
  engaged: boolean;
  cancelled: boolean;
  releaseQueued: boolean;
  releaseAt: number;
}

export function idleHold(): HoldState {
  return { active: false, since: 0, engaged: false, cancelled: false, releaseQueued: false, releaseAt: 0 };
}

export type HoldPhase = 'ready' | 'engaged' | 'released' | 'cancelled' | 'hold';
export type GesturePose = 'OPEN_PALM' | 'PINCH' | 'FIST' | 'VICTORY' | 'POINT' | 'THUMB_UP' | 'UNKNOWN';

export interface GestureEdge { pose: GesturePose; phase: HoldPhase }
export class GestureEdgeLatch {
  private pose: GesturePose = 'UNKNOWN';
  private since = 0;
  private previous: GesturePose = 'UNKNOWN';
  private cancelAt = -Infinity;
  private suppressed = false;
  public next(pose: GesturePose, since: number, accepted: boolean, down = false): GestureEdge | null {
    let edge: GestureEdge | null = null;
    if (pose !== this.previous) this.previous = pose;
    if (since < this.cancelAt) return null;
    if (pose !== this.pose) {
      if (this.pose !== 'UNKNOWN' && pose !== 'UNKNOWN') {
        if (accepted) edge = { pose: this.pose, phase: 'released' };
        else if (pose !== 'OPEN_PALM') edge = { pose: this.pose, phase: 'cancelled' };
      }
      this.pose = pose;
      this.since = since;
    }
    if (!accepted) this.suppressed = true;
    else if (pose !== 'UNKNOWN') {
      if (!this.suppressed && !down && since - this.since <= 48) edge = { pose, phase: 'ready' };
      this.suppressed = false;
    }
    return edge;
  }
  public engage(): boolean {
    if (this.since < this.cancelAt) return false;
    this.cancelAt = Infinity;
    return true;
  }
  public cancel(at: number): void {
    this.cancelAt = at;
    this.suppressed = true;
  }
  public reset(): void {
    this.pose = 'UNKNOWN'; this.previous = 'UNKNOWN'; this.since = 0; this.cancelAt = -Infinity;
  }
}

/** Confirm a sustained press without delaying its original timing or repeating on held frames. */
export function advanceHold(hold: HoldState, down: boolean, now: number, started = false): HoldPhase | 'hold' {
  if (down) {
    if (!hold.active) {
      hold.active = true;
      hold.since = started ? now : now - 38;
      hold.engaged = false;
      hold.cancelled = false;
      hold.releaseQueued = false;
    }
    if (!hold.engaged && !hold.cancelled && now - hold.since >= 55) {
      hold.engaged = true;
      return 'engaged';
    }
    return hold.engaged ? 'hold' : 'ready';
  }
  if (!hold.active) return 'ready';
  const engaged = hold.engaged;
  const cancelled = hold.cancelled;
  Object.assign(hold, idleHold());
  return engaged ? 'released' : cancelled ? 'cancelled' : 'ready';
}

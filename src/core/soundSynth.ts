import { clamp } from './handGeometry';
import { renderPalm, palmLabel, type PalmAnchor } from './palmField';

/** Adaptive panner, not a new sound for each button. Camera gestures start silent until a click. */
class SpatialAudio {
  private ctx: AudioContext | null = null;
  private enabled = true;
  private volume = 0.42;
  private recent = new Map<string, number>();
  private ensure(): AudioContext | null {
    if (!this.enabled) return null;
    try {
      const Audio = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx ??= new Audio();
      if (this.ctx.state === 'suspended') void this.ctx.resume().catch(() => undefined);
      return this.ctx;
    } catch { return null; }
  }
  public toggle(): boolean { this.enabled = !this.enabled; return this.enabled; }
  public setVolume(v: number): void { this.volume = clamp(v, 0, 1); }
  public getVolume(): number { return this.volume; }
  public tone(freq: number, duration: number, gain: number, pan: number, wave: OscillatorType = 'sine', to = freq, tag = ''): void {
    const nowMs = performance.now();
    if (tag && nowMs - (this.recent.get(tag) ?? -10000) < 50) return;
    const ctx = this.ensure();
    if (!ctx || this.volume <= 0) return;
    if (tag) this.recent.set(tag, nowMs);
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const amp = ctx.createGain();
    const panner = ctx.createStereoPanner();
    const end = now + Math.min(0.25, duration);
    osc.type = wave;
    osc.frequency.setValueAtTime(freq, now);
    osc.frequency.exponentialRampToValueAtTime(Math.max(75, to), end);
    amp.gain.setValueAtTime(0.0001, now);
    amp.gain.linearRampToValueAtTime(clamp(gain, 0.001, 0.085) * this.volume, now + 0.008);
    amp.gain.exponentialRampToValueAtTime(0.0001, end);
    panner.pan.value = clamp(pan, -1, 1);
    osc.connect(amp).connect(panner).connect(ctx.destination);
    osc.start(now);
    osc.stop(end + 0.012);
    osc.onended = () => { osc.disconnect(); amp.disconnect(); panner.disconnect(); };
  }
  public playTick(freq = 820, duration = 0.045, gainPeak = 0.05, pan = 0, tag = ''): void { this.tone(freq, duration, gainPeak * 1.6, pan, 'sine', freq * 1.16, tag); }
  public playPinchEngage(pan = 0, tag = ''): void { this.tone(550, 0.055, 0.032, pan, 'sine', 760, tag); }
  public playPinchRelease(pan = 0, tag = ''): void { this.tone(420, 0.052, 0.021, pan, 'triangle', 310, tag); }
  public playModeSwitch(pan = 0, _tag = ''): void {
    [440, 660, 880].forEach((f, i) => {
      // Preserve gaps between the notes by quantizing a short tag only once.
      const ctx = this.ensure();
      if (!ctx || !this.enabled || this.volume <= 0) return;
      const now = ctx.currentTime + i * 0.045;
      const osc = ctx.createOscillator(), amp = ctx.createGain(), panner = ctx.createStereoPanner();
      osc.frequency.value = f;
      amp.gain.setValueAtTime(0.0001, now);
      amp.gain.linearRampToValueAtTime(0.017 * this.volume, now + 0.01);
      amp.gain.exponentialRampToValueAtTime(0.0001, now + 0.1);
      panner.pan.value = clamp(pan, -1, 1);
      osc.connect(amp).connect(panner).connect(ctx.destination);
      osc.start(now); osc.stop(now + 0.112);
      osc.onended = () => { osc.disconnect(); amp.disconnect(); panner.disconnect(); };
    });
  }
  public playPulse(pan = 0, tag = ''): void { this.tone(180, 0.17, 0.046, pan, 'sine', 465, tag); }
  public playDenied(pan = 0, tag = ''): void { this.tone(185, 0.075, 0.023, pan, 'triangle', 152, tag); }
  public noise(duration: number, strength: number, pan: number, tag = ''): void {
    const nowMs = performance.now();
    if (tag && nowMs - (this.recent.get(tag) ?? -10000) < 90) return;
    const ctx = this.ensure();
    if (!ctx || this.volume <= 0) return;
    if (tag) this.recent.set(tag, nowMs);
    const frames = Math.ceil(ctx.sampleRate * duration);
    const buffer = ctx.createBuffer(1, frames, ctx.sampleRate);
    let seed = nowMs | 0;
    for (let i = 0; i < frames; i++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; buffer.getChannelData(0)[i] = (seed / 2147483648 - 1) * (1 - i / frames); }
    const source = ctx.createBufferSource(), filter = ctx.createBiquadFilter(), gain = ctx.createGain(), panner = ctx.createStereoPanner();
    source.buffer = buffer;
    filter.type = 'lowpass'; filter.frequency.value = 480;
    gain.gain.value = strength * this.volume * 0.18;
    panner.pan.value = clamp(pan, -1, 1);
    source.connect(filter).connect(gain).connect(panner).connect(ctx.destination);
    source.start();
    source.onended = () => { source.disconnect(); filter.disconnect(); gain.disconnect(); panner.disconnect(); };
  }
  public stageTone(palm: PalmAnchor, kind: 'lock' | 'release' | 'cancel' | 'snap' | 'push', strength = 1): void {
    const pan = palm.x * 2 - 1;
    if (kind === 'lock') this.tone(510, 0.078, 0.029 * strength, pan, 'sine', 680, 'lock');
    else if (kind === 'release') this.tone(480, 0.11, 0.035 * strength, pan, 'sine', 290, 'release');
    else if (kind === 'cancel') this.playDenied(pan, 'cancel');
    else if (kind === 'snap') this.tone(890, 0.06, 0.031 * strength, pan, 'triangle', 1110, 'snap');
    else this.playPulse(pan, 'push' + Math.floor(performance.now() / 115));
  }
  public cancelAll(): void {
    this.recent.clear();
    this.enabled = false;
    if (this.ctx && this.ctx.state !== 'closed') void this.ctx.close().catch(() => undefined);
    this.ctx = null;
    this.enabled = true;
  }
}

export const soundSynth = new SpatialAudio();
export type { PalmAnchor };
export { renderPalm, palmLabel };

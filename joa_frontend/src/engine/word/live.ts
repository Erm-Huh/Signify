/**
 * Continuous (sliding-window) word recognition. Port of water_backend/app/live.py:
 * `resample_window`, `LandmarkBuffer`, `SignSmoother`, the scheduling rule of
 * `InferenceScheduler` and `LiveRecognizer.classify_window` / `_job`.
 *
 * Threads become one worker: landmarks are appended as they arrive and `tick(now)`
 * runs at most one window job every `intervalS`, skipping (not queueing) while busy.
 */
import { FRAME_SIZE, type Frames } from './landmarks';
import { interpolate } from './resample';
import { landmarksToFeatures, VideoError } from './preprocessing';
import type { SignRecognizer } from './model';

export interface LiveConfig {
  windowS: number;
  intervalS: number;
  smoothingWindows: number;
  minStableWindows: number;
  cooldownS: number;
  bufferS: number;
  historySize: number;
}

export const DEFAULT_LIVE_CONFIG: LiveConfig = {
  windowS: 2.0,
  intervalS: 0.5,
  smoothingWindows: 3,
  minStableWindows: 2,
  cooldownS: 1.5,
  bufferS: 4.0,
  historySize: 8,
};

export function validateLiveConfig(cfg: LiveConfig, rec: SignRecognizer): LiveConfig {
  const maxWindow = (rec.maxFrames - 1) / rec.fps;
  const minWindow = (rec.minFrames - 1) / rec.fps;
  if (!(minWindow <= cfg.windowS && cfg.windowS <= maxWindow + 1e-9)) {
    throw new Error(`windowS must be in [${minWindow.toFixed(2)}, ${maxWindow.toFixed(2)}] s`);
  }
  if (cfg.intervalS <= 0 || cfg.smoothingWindows < 1 || cfg.minStableWindows < 1) throw new Error('invalid live config');
  if (cfg.cooldownS < 0 || cfg.bufferS < cfg.windowS) throw new Error('invalid live config');
  return cfg;
}

/** np.interp(x, xp, fp) for increasing xp, numpy's formula. */
export function npInterp(x: number, xp: Float64Array, fp: Float64Array): number {
  const n = xp.length;
  if (x <= xp[0]!) return fp[0]!;
  if (x >= xp[n - 1]!) return fp[n - 1]!;
  let lo = 0, hi = n - 1; // xp[lo] <= x < xp[hi]
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xp[mid]! <= x) lo = mid;
    else hi = mid;
  }
  if (x === xp[lo]) return fp[lo]!;
  const slope = (fp[lo + 1]! - fp[lo]!) / (xp[lo + 1]! - xp[lo]!);
  return slope * (x - xp[lo]!) + fp[lo]!;
}

/** Landmarks at `times` -> evenly spaced `fps` frames covering [tEnd - windowS, tEnd]. */
export function resampleWindow(times: Float64Array, frames: Frames, tEnd: number, windowS: number, fps: number): Frames {
  if (times.length === 0) return { T: 0, data: new Float32Array(0) };
  tEnd = Math.min(tEnd, times[times.length - 1]!);
  const tStart = Math.max(tEnd - windowS, times[0]!);
  const n = Math.floor((tEnd - tStart) * fps + 1e-6) + 1;
  const idx = Float64Array.from({ length: times.length }, (_, i) => i);
  const positions = new Float64Array(n);
  for (let k = 0; k < n; k++) positions[k] = npInterp(tEnd - (n - 1 - k) / fps, times, idx);
  const out = interpolate({ T: frames.T, D: FRAME_SIZE, data: frames.data }, positions);
  return { T: out.T, data: out.data };
}

/** Ring buffer of (timestamp, landmarks), bounded by duration and count. */
export class LandmarkBuffer {
  private items: { t: number; lm: Float32Array }[] = [];
  constructor(readonly seconds: number, readonly maxItems = 600) {}

  append(t: number, landmarks: Float32Array): void {
    const last = this.items[this.items.length - 1];
    if (last && t <= last.t) return; // out of order / duplicate timestamp
    this.items.push({ t, lm: landmarks });
    if (this.items.length > this.maxItems) this.items.shift();
    while (this.items.length && t - this.items[0]!.t > this.seconds) this.items.shift();
  }

  /** Frames of the last `windowS` seconds plus one earlier frame for interpolation. */
  snapshot(windowS: number): { times: Float64Array; frames: Frames } {
    const items = this.items;
    if (!items.length) return { times: new Float64Array(0), frames: { T: 0, data: new Float32Array(0) } };
    const tLast = items[items.length - 1]!.t;
    let k = items.findIndex((it) => it.t >= tLast - windowS);
    const sel = items.slice(Math.max(0, k - 1));
    const data = new Float32Array(sel.length * FRAME_SIZE);
    sel.forEach((it, i) => data.set(it.lm, i * FRAME_SIZE));
    return { times: Float64Array.from(sel, (it) => it.t), frames: { T: sel.length, data } };
  }

  /** All buffered items between start and end (inclusive), for the manual capture. */
  range(start: number, end: number): { times: Float64Array; frames: Frames } {
    const sel = this.items.filter((it) => it.t >= start && it.t <= end);
    const data = new Float32Array(sel.length * FRAME_SIZE);
    sel.forEach((it, i) => data.set(it.lm, i * FRAME_SIZE));
    return { times: Float64Array.from(sel, (it) => it.t), frames: { T: sel.length, data } };
  }

  clear(): void {
    this.items = [];
  }

  get length(): number {
    return this.items.length;
  }
}

export interface WindowResult {
  tEnd: number;
  probs: Float64Array | null;
  partialView: boolean;
  reason: string;
  inferMs: number;
}

export interface LiveDecision {
  state: 'waiting' | 'idle' | 'sign' | 'not_sure';
  label: string | null;
  confidence: number;
  top: [string, number][];
  reason: string;
  emitted: string[];
  justEmitted: string | null;
  stable: boolean;
  tEnd: number;
  decidedAt: number;
}

export const waitingDecision = (): LiveDecision => ({
  state: 'waiting', label: null, confidence: 0, top: [], reason: '', emitted: [], justEmitted: null, stable: false, tEnd: 0, decidedAt: 0,
});

/** Temporal smoothing + calibrated rejection + cooldown (SignSmoother). */
export class SignSmoother {
  private probs: Float64Array[] = [];
  private streakLabel: string | null = null;
  private streak = 0;
  private lastEmitT = -Infinity;
  private lastEmitted: string | null = null;
  private armed = true;
  readonly history: string[] = [];

  constructor(readonly labels: string[], readonly threshold: number, readonly cfg: LiveConfig) {}

  update(r: WindowResult): LiveDecision {
    const base = { emitted: [...this.history], justEmitted: null, stable: false, tEnd: 0, decidedAt: 0 };
    if (r.probs === null) {
      this.probs = [];
      this.streakLabel = null; this.streak = 0; this.armed = true;
      return { ...base, state: 'idle', label: null, confidence: 0, top: [], reason: r.reason };
    }
    this.probs.push(r.probs);
    if (this.probs.length > this.cfg.smoothingWindows) this.probs.shift();
    const n = r.probs.length;
    const mean = new Float64Array(n);
    // np.mean(np.stack(probs), axis=0): pairwise sum is exact enough; same order as numpy for <= 8 rows
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (const p of this.probs) s += p[i]!;
      mean[i] = s / this.probs.length;
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => mean[b]! - mean[a]! || a - b).slice(0, 3);
    const top = order.map((i) => [this.labels[i]!, mean[i]!] as [string, number]);
    const [label, conf] = top[0]!;
    const confident = conf >= this.threshold && !r.partialView;
    if (!confident) {
      this.streakLabel = null; this.streak = 0; this.armed = true;
      return { ...base, state: 'not_sure', label: null, confidence: conf, top, reason: r.partialView ? 'partial_view' : 'low_confidence' };
    }
    if (label === this.streakLabel) this.streak += 1;
    else {
      this.streakLabel = label; this.streak = 1;
      if (label !== this.lastEmitted) this.armed = true;
    }
    let just: string | null = null;
    if (this.streak >= this.cfg.minStableWindows && r.tEnd - this.lastEmitT >= this.cfg.cooldownS && (label !== this.lastEmitted || this.armed)) {
      this.history.push(label);
      if (this.history.length > this.cfg.historySize) this.history.shift();
      this.lastEmitT = r.tEnd; this.lastEmitted = label; this.armed = false;
      just = label;
    }
    return {
      state: 'sign', label, confidence: conf, top, reason: '', emitted: [...this.history], justEmitted: just,
      stable: this.streak >= this.cfg.minStableWindows, tEnd: 0, decidedAt: 0,
    };
  }
}

/** LiveRecognizer.classify_window: a landmark window -> calibrated probabilities (or a reason). */
export async function classifyWindow(rec: SignRecognizer, cfg: LiveConfig, times: Float64Array, frames: Frames): Promise<WindowResult> {
  if (times.length === 0) return { tEnd: 0, probs: null, partialView: false, reason: 'no_frames', inferMs: 0 };
  const tEnd = times[times.length - 1]!;
  const uniform = resampleWindow(times, frames, tEnd, cfg.windowS, rec.fps);
  const start = performance.now();
  let prepared;
  try {
    prepared = landmarksToFeatures(uniform, rec.fps, {
      featureSet: rec.featureSet, modelFps: rec.fps, minFrames: rec.minFrames, maxFrames: rec.maxFrames,
    });
  } catch (e) {
    if (e instanceof VideoError) return { tEnd, probs: null, partialView: false, reason: e.code, inferMs: 0 };
    throw e;
  }
  const pred = await rec.predict(prepared.features, prepared.T, rec.signs.length);
  return { tEnd, probs: pred.probs, partialView: prepared.partialView, reason: '', inferMs: performance.now() - start };
}

export interface LiveStats {
  windows: number;
  staleWindows: number;
  skippedBusy: number;
  inferMs: number[];
  resultLagMs: number[];
}

/** Single-threaded LiveRecognizer: `push(t, landmarks)`, `tick(now)`, read `decision`. */
export class LiveRecognizer {
  readonly buffer: LandmarkBuffer;
  readonly smoother: SignSmoother;
  decision: LiveDecision = waitingDecision();
  /** Raw (unsmoothed) result of the last classified window. */
  lastResult: WindowResult | null = null;
  readonly stats: LiveStats = { windows: 0, staleWindows: 0, skippedBusy: 0, inferMs: [], resultLagMs: [] };
  private lastSched = -Infinity;
  private lastTEnd: number | null = null;
  private busy = false;
  /** The running window job, if any (tests and shutdown await it). */
  pendingJob: Promise<boolean> | null = null;

  constructor(readonly rec: SignRecognizer, readonly cfg: LiveConfig = DEFAULT_LIVE_CONFIG, private readonly clock: () => number = () => performance.now() / 1000) {
    validateLiveConfig(cfg, rec);
    this.buffer = new LandmarkBuffer(cfg.bufferS);
    this.smoother = new SignSmoother(rec.signs.map((s) => s.label), rec.notSureBelow, cfg);
  }

  push(t: number, landmarks: Float32Array): void {
    this.buffer.append(t, landmarks);
  }

  /** Schedule a window if the interval elapsed and no job is running. Resolves when the job ends. */
  tick(now: number): Promise<boolean> | false {
    if (this.buffer.length === 0) return false;
    if (now - this.lastSched < this.cfg.intervalS) return false;
    if (this.busy) {
      this.stats.skippedBusy++;
      this.lastSched = now;
      return false;
    }
    this.lastSched = now;
    this.busy = true;
    const p = this.job().then(() => true).finally(() => { this.busy = false; });
    this.pendingJob = p;
    return p;
  }

  private async job(): Promise<void> {
    const { times, frames } = this.buffer.snapshot(this.cfg.windowS);
    if (times.length && this.lastTEnd !== null && times[times.length - 1]! <= this.lastTEnd) {
      this.stats.staleWindows++;
      return;
    }
    if (times.length) this.lastTEnd = times[times.length - 1]!;
    const result = await classifyWindow(this.rec, this.cfg, times, frames);
    this.lastResult = result;
    const decision = this.smoother.update(result);
    decision.tEnd = result.tEnd;
    decision.decidedAt = this.clock();
    this.stats.windows++;
    if (result.probs !== null) {
      pushBounded(this.stats.inferMs, result.inferMs);
      pushBounded(this.stats.resultLagMs, (this.clock() - result.tEnd) * 1000);
    }
    this.decision = decision;
  }

  reset(): void {
    this.buffer.clear();
    this.lastTEnd = null;
  }
}

export function pushBounded(arr: number[], v: number, max = 120): void {
  arr.push(v);
  if (arr.length > max) arr.shift();
}

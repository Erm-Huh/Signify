/**
 * Rule-based J / Z trajectory detection. Port of water_backend/app/asl_alphabet/motion.py
 * (upstream, MIT). Positions are float32 "hand widths"; the smoothed trajectory is float64
 * (np.convolve with a float64 kernel), exactly as in NumPy.
 */
import { pairwiseSum } from './numeric';

export const WRIST = 0;
export const INDEX_TIP = 8;
export const PINKY_TIP = 20;
export const J_SHAPES = new Set(['i', 'j']);
export const Z_SHAPES = new Set(['d', 'z']);
export const HISTORY_FRAMES = 45;
export const MIN_PATH_LENGTH = 0.55;
export const MOVING_THRESHOLD = 0.035;
export const J_MIN_DESCENT = 0.2;
export const J_MIN_HOOK = 0.12;
export const Z_MIN_REVERSALS = 2;
export const Z_MIN_HORIZONTAL = 0.3;
export const SMOOTHING = 5;
const f = Math.fround;

export interface MotionStats {
  path: number;
  net: number;
  descent: number;
  horizontal: number;
  hook: number;
  reversals: number;
}

function reversals(values: number[], deadzone: number): number {
  let sign = 0, count = 0;
  for (const v of values) {
    if (Math.abs(v) < deadzone) continue;
    const cur = v > 0 ? 1 : -1;
    if (sign && cur !== sign) count++;
    sign = cur;
  }
  return count;
}

export class MotionTracker {
  readonly buffer: Float32Array[] = [];
  constructor(readonly history = HISTORY_FRAMES) {}

  reset(): void {
    this.buffer.length = 0;
  }

  /** Feed raw pixel landmarks (interleaved float32), not the normalised ones. */
  update(px: Float32Array): void {
    let lox = Infinity, loy = Infinity, hix = -Infinity, hiy = -Infinity;
    for (let i = 0; i < px.length; i += 2) {
      lox = Math.min(lox, px[i]!); hix = Math.max(hix, px[i]!);
      loy = Math.min(loy, px[i + 1]!); hiy = Math.max(hiy, px[i + 1]!);
    }
    const handSize = Math.max(f(hix - lox), f(hiy - loy));
    if (handSize <= 0) return;
    const hs32 = f(handSize);
    this.buffer.push(px.map((v) => f(v / hs32)));
    if (this.buffer.length > this.history) this.buffer.shift();
  }

  ready(): boolean {
    return this.buffer.length >= Math.max(6, Math.floor(this.history / 3));
  }

  private trajectory(index: number): [number, number][] {
    const raw = this.buffer.map((fr) => [fr[2 * index]!, fr[2 * index + 1]!] as [number, number]);
    let track = raw;
    if (SMOOTHING > 1 && raw.length >= SMOOTHING) {
      const pad = SMOOTHING >> 1;
      const padded = [...Array(pad).fill(raw[0]), ...raw, ...Array(pad).fill(raw[raw.length - 1])] as [number, number][];
      const k = 1 / SMOOTHING;
      track = [];
      for (let i = 0; i + SMOOTHING <= padded.length && track.length < raw.length; i++) {
        let sx = 0, sy = 0;
        for (let j = 0; j < SMOOTHING; j++) { sx += padded[i + j]![0] * k; sy += padded[i + j]![1] * k; }
        track.push([sx, sy]);
      }
    }
    const [x0, y0] = track[0]!;
    return track.map(([x, y]) => [x - x0, y - y0]);
  }

  speed(): number {
    if (this.buffer.length < 2) return 0;
    const recent = this.buffer.slice(-4).map((fr) => [fr[2 * WRIST]!, fr[2 * WRIST + 1]!]);
    const norms: number[] = [];
    for (let i = 1; i < recent.length; i++) {
      const dx = f(recent[i]![0]! - recent[i - 1]![0]!);
      const dy = f(recent[i]![1]! - recent[i - 1]![1]!);
      norms.push(f(Math.sqrt(f(f(dx * dx) + f(dy * dy)))));
    }
    return f(pairwiseSum(norms, 0, norms.length, true) / norms.length);
  }

  isMoving(): boolean {
    return this.speed() > MOVING_THRESHOLD;
  }

  stats(index: number): MotionStats | null {
    if (!this.ready()) return null;
    const track = this.trajectory(index);
    const steps: [number, number][] = [];
    for (let i = 1; i < track.length; i++) steps.push([track[i]![0] - track[i - 1]![0], track[i]![1] - track[i - 1]![1]]);
    if (!steps.length) return null;
    const norms = steps.map(([x, y]) => Math.sqrt(x * x + y * y));
    const path = pairwiseSum(norms);
    const deadzone = Math.max(path / 40.0, 1e-3);
    const last = track[track.length - 1]!;
    let maxY = -Infinity, argMaxY = 0, maxX = -Infinity, minX = Infinity;
    track.forEach(([x, y], i) => {
      if (y > maxY) { maxY = y; argMaxY = i; }
      maxX = Math.max(maxX, x); minX = Math.min(minX, x);
    });
    return {
      path,
      net: Math.sqrt(last[0] * last[0] + last[1] * last[1]),
      descent: maxY - track[0]![1],
      horizontal: maxX - minX,
      hook: Math.abs(last[0] - track[argMaxY]![0]),
      reversals: reversals(steps.map((s) => s[0]), deadzone),
    };
  }

  /** 'j', 'z', 'i', 'd' or null. Only ever overrides a compatible handshape. */
  classify(staticLabel: string | null): string | null {
    const label = (staticLabel ?? '').toLowerCase();
    if (J_SHAPES.has(label)) {
      const s = this.stats(PINKY_TIP);
      if (s && s.path >= MIN_PATH_LENGTH && s.descent >= J_MIN_DESCENT && s.hook >= J_MIN_HOOK) return 'j';
      return label === 'j' && s && s.path < MIN_PATH_LENGTH ? 'i' : null;
    }
    if (Z_SHAPES.has(label)) {
      const s = this.stats(INDEX_TIP);
      if (s && s.path >= MIN_PATH_LENGTH && s.reversals >= Z_MIN_REVERSALS && s.horizontal >= Z_MIN_HORIZONTAL) return 'z';
      return label === 'z' && s && s.path < MIN_PATH_LENGTH ? 'd' : null;
    }
    return null;
  }
}

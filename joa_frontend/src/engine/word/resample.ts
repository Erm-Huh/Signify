/**
 * Time resampling shared by training and the browser.
 * Port of water_backend/app/gesturesign/resample.py (GestureSign, MIT): positions are
 * `k * src / dst` in float64, values are linearly interpolated, and a missing (NaN)
 * neighbour makes the output take the nearer of the two source frames as is.
 *
 * Sequences are [T, D] row-major Float32Array (D = values per frame).
 */
export interface Seq {
  T: number;
  D: number;
  data: Float32Array;
}

export function resampledLength(T: number, srcFps: number, dstFps: number): number {
  if (T <= 1) return T;
  return Math.floor(((T - 1) * dstFps) / srcFps + 1e-9) + 1;
}

/** Sample `seq` (time on axis 0) at fractional frame `positions`. */
export function interpolate(seq: Seq, positions: Float64Array): Seq {
  const { T, D, data } = seq;
  const n = positions.length;
  const out = new Float32Array(n * D);
  for (let k = 0; k < n; k++) {
    const p = positions[k]!;
    const i0 = Math.min(Math.floor(p), T - 1);
    const i1 = Math.min(i0 + 1, T - 1);
    const w = p - i0;
    const a0 = i0 * D;
    const b0 = i1 * D;
    const o = k * D;
    for (let d = 0; d < D; d++) {
      const a = data[a0 + d]!;
      const b = data[b0 + d]!;
      out[o + d] = Number.isFinite(a) && Number.isFinite(b) ? a + (b - a) * w : w < 0.5 ? a : b;
    }
  }
  return { T: n, D, data: out };
}

/** Resample a sequence recorded at `srcFps` to `dstFps` (first output frame = first input frame). */
export function resample(seq: Seq, srcFps: number, dstFps = 30.0): Seq {
  const T = seq.T;
  const n = resampledLength(T, srcFps, dstFps);
  if (n === T && srcFps === dstFps) return seq;
  if (T <= 1) return seq;
  const positions = new Float64Array(n);
  for (let k = 0; k < n; k++) positions[k] = (k * srcFps) / dstFps;
  return interpolate(seq, positions);
}

/** Squeeze sequences longer than `maxLen` onto exactly `maxLen` frames; shorter ones unchanged. */
export function fitLength(seq: Seq, maxLen: number): Seq {
  const T = seq.T;
  if (maxLen >= T) return seq;
  const positions = new Float64Array(maxLen);
  for (let k = 0; k < maxLen; k++) positions[k] = (k * (T - 1)) / (maxLen - 1);
  return interpolate(seq, positions);
}

/**
 * 1-euro filter over the 21 landmarks. Port of water_backend/app/asl_alphabet/smoothing.py
 * (upstream, MIT). Arrays are float32 as in NumPy; Python scalars are float64.
 */
export const MIN_CUTOFF = 0.8;
export const BETA = 0.02;
export const D_CUTOFF = 1.0;
export const MIN_DT = 1e-3;
export const MAX_DT = 1.0;
const f = Math.fround;
const TWO_PI_F32 = f(2.0 * Math.PI);

const alpha64 = (cutoff: number, dt: number): number => {
  const tau = 1.0 / (2.0 * Math.PI * cutoff);
  return 1.0 / (1.0 + tau / dt);
};
const alpha32 = (cutoff32: number, dt: number): number => {
  const tau = f(1.0 / f(TWO_PI_F32 * cutoff32));
  return f(1.0 / f(1.0 + f(tau / f(dt))));
};

export class OneEuroFilter {
  private xPrev: Float32Array | null = null;
  private dxPrev: Float32Array | null = null;
  private tPrev = 0;

  constructor(readonly minCutoff = MIN_CUTOFF, readonly beta = BETA, readonly dCutoff = D_CUTOFF) {}

  reset(): void {
    this.xPrev = null;
    this.dxPrev = null;
  }

  /** x: interleaved (N, 2) float32 pixel points. */
  apply(x: Float32Array, timestamp: number): Float32Array {
    if (this.xPrev === null || this.dxPrev === null) {
      this.xPrev = x.slice();
      this.dxPrev = new Float32Array(x.length);
      this.tPrev = timestamp;
      return x.slice();
    }
    const dt = Math.min(Math.max(timestamp - this.tPrev, MIN_DT), MAX_DT);
    const dt32 = f(dt);
    const aD = alpha64(this.dCutoff, dt);
    const aD32 = f(aD), oneMinusAD32 = f(1.0 - aD);
    const n = x.length / 2;
    const out = new Float32Array(x.length);
    const dxHat = new Float32Array(x.length);
    const minC = f(this.minCutoff), beta = f(this.beta);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 2; c++) {
        const k = 2 * i + c;
        const dx = f(f(x[k]! - this.xPrev[k]!) / dt32);
        dxHat[k] = f(f(aD32 * dx) + f(oneMinusAD32 * this.dxPrev[k]!));
      }
      const hx = dxHat[2 * i]!, hy = dxHat[2 * i + 1]!;
      const speed = f(Math.sqrt(f(f(hx * hx) + f(hy * hy))));
      const cutoff = f(minC + f(beta * speed));
      const a = alpha32(cutoff, dt);
      const oneMinusA = f(1.0 - a);
      for (let c = 0; c < 2; c++) {
        const k = 2 * i + c;
        out[k] = f(f(a * x[k]!) + f(oneMinusA * this.xPrev[k]!));
      }
    }
    this.xPrev = out;
    this.dxPrev = dxHat;
    this.tPrev = timestamp;
    return out;
  }
}

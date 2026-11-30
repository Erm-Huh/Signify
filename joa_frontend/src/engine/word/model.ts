/**
 * GestureSign word model, runtime-agnostic. Port of water_backend/app/model.py:
 * confidence = softmax(logits / temperature) over the shipped signs (unshipped get 0),
 * with the temperature and "not sure" threshold fitted upstream (model-meta.json).
 * The ONNX session is injected (`LogitsFn`) so the same code runs in a worker and in Node.
 */
import { FEATURE_VERSION, sequenceFeatureDim, type FeatureSet } from './features';

export interface ModelMeta {
  version: string;
  featureVersion: number;
  featureSet: FeatureSet;
  fps: number;
  minFrames: number;
  maxFrames: number;
  featureDim: number;
  classes: number;
  calibration: { temperature: number; notSureBelow: number };
  metrics?: unknown;
}

export interface SignLabel {
  index: number;
  sign: string;
  label: string;
  shipped: boolean;
}

export interface Guess {
  index: number;
  sign: string;
  label: string;
  confidence: number;
}

export interface Prediction {
  top: Guess[];
  confident: boolean;
  inferenceMs: number;
}

/** features [T, featureDim] -> logits [classes]. */
export type LogitsFn = (features: Float32Array, T: number) => Promise<Float32Array>;

export class ModelLoadError extends Error {}

export class SignRecognizer {
  readonly featureSet: FeatureSet;
  readonly featureDim: number;
  readonly fps: number;
  readonly minFrames: number;
  readonly maxFrames: number;
  readonly temperature: number;
  readonly notSureBelow: number;
  readonly signs: SignLabel[];
  readonly shipped: boolean[];

  constructor(readonly meta: ModelMeta, labels: { signs: SignLabel[] }, private readonly logitsFn: LogitsFn) {
    if (meta.metrics == null || String(meta.version ?? '').startsWith('stub')) {
      throw new ModelLoadError('model-meta.json describes an untrained stub model; refusing.');
    }
    if (meta.featureVersion !== FEATURE_VERSION) {
      throw new ModelLoadError(`Model expects feature version ${meta.featureVersion}, this port implements ${FEATURE_VERSION}.`);
    }
    this.featureSet = meta.featureSet;
    this.featureDim = meta.featureDim;
    if (sequenceFeatureDim(this.featureSet) !== this.featureDim) {
      throw new ModelLoadError('featureDim in model-meta.json does not match the preprocessing.');
    }
    this.fps = meta.fps;
    this.minFrames = meta.minFrames;
    this.maxFrames = meta.maxFrames;
    this.temperature = meta.calibration.temperature;
    this.notSureBelow = meta.calibration.notSureBelow;
    const signs = labels.signs.slice().sort((a, b) => a.index - b.index);
    if (signs.length !== meta.classes || signs.some((s, i) => s.index !== i)) {
      throw new ModelLoadError('labels.json indices do not cover every model class.');
    }
    this.signs = signs;
    this.shipped = signs.map((s) => !!s.shipped);
  }

  get version(): string {
    return this.meta.version;
  }

  logits(features: Float32Array, T: number): Promise<Float32Array> {
    return this.logitsFn(features, T);
  }

  /** Calibrated softmax over shipped signs (float64), as upstream decision.ts. */
  probabilities(logits: ArrayLike<number>): Float64Array {
    const n = logits.length;
    const z = new Float64Array(n);
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      z[i] = this.shipped[i] ? logits[i]! / this.temperature : -Infinity;
      if (this.shipped[i] && z[i]! > max) max = z[i]!;
    }
    let sum = 0;
    for (let i = 0; i < n; i++) {
      z[i] = Math.exp(z[i]! - max);
      sum += z[i]!;
    }
    for (let i = 0; i < n; i++) z[i] = z[i]! / sum;
    return z;
  }

  topK(probs: ArrayLike<number>, k: number): Guess[] {
    const order = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b]! - probs[a]! || a - b);
    return order.slice(0, k).map((i) => ({ index: i, sign: this.signs[i]!.sign, label: this.signs[i]!.label, confidence: probs[i]! }));
  }

  async predict(features: Float32Array, T: number, k = 3): Promise<Prediction & { probs: Float64Array }> {
    if (features.length !== T * this.featureDim) throw new Error(`expected [T, ${this.featureDim}] features`);
    if (!(this.minFrames <= T && T <= this.maxFrames)) throw new Error(`T=${T} outside [${this.minFrames}, ${this.maxFrames}]`);
    const start = performance.now();
    const logits = await this.logitsFn(features, T);
    const inferenceMs = performance.now() - start;
    for (const v of logits) if (!Number.isFinite(v)) throw new Error('model returned non-finite logits');
    const probs = this.probabilities(logits);
    const top = this.topK(probs, k);
    return { top, confident: top[0]!.confidence >= this.notSureBelow, inferenceMs, probs };
  }
}

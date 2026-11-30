/**
 * A-Z fingerspelling CNN (upstream MediaPipe-ASL-sign-language-recognition) and the per-stream
 * temporal state. Port of water_backend/app/models/alphabet_recognizer.py (AlphabetModel +
 * AlphabetStream). Scores are a PLAIN softmax, not calibrated: never compare them with the
 * word model's calibrated probabilities.
 */
import type * as OrtNS from 'onnxruntime-web';
import { pairwiseSum } from './numeric';
import { MotionTracker } from './motion';
import { normalizeLandmarks, renderSkeleton, MODEL_INPUT_SIZE } from './preprocessing';
import type { Image3 } from './cv-raster';
import { OneEuroFilter } from './smoothing';
import { COMMIT_CONFIDENCE, CONFIDENCE_FLOOR, SMOOTHING_WINDOW, SpellingBuffer } from './spelling';

const f = Math.fround;
export type ImageLogitsFn = (img: Image3) => Promise<Float32Array>;

export async function alphabetLogitsFn(ort: typeof OrtNS, session: OrtNS.InferenceSession): Promise<ImageLogitsFn> {
  const input = session.inputNames[0]!;
  return async (img) => {
    const x = new ort.Tensor('float32', Float32Array.from(img.data), [1, img.height, img.width, 3]);
    const out = await session.run({ [input]: x }, ['logits']);
    const logits = out['logits']!;
    const data = (logits.data as Float32Array).slice();
    x.dispose?.();
    logits.dispose?.();
    return data;
  };
}

export interface LetterGuess {
  label: string;
  confidence: number;
}

export class AlphabetModel {
  readonly size = MODEL_INPUT_SIZE;
  constructor(readonly classNames: string[], private readonly logitsFn: ImageLogitsFn) {
    if (classNames.length !== 26) throw new Error(`expected 26 classes, got ${classNames.length}`);
  }

  static parseClassNames(text: string): string[] {
    return text.trim().split(',');
  }

  logits(img: Image3): Promise<Float32Array> {
    return this.logitsFn(img);
  }

  /** Upstream softmax on the float32 logits (float32 result, like NumPy). */
  static softmax(logits: Float32Array): Float32Array {
    let max = -Infinity;
    for (const v of logits) max = Math.max(max, v);
    const e = logits.map((v) => f(Math.exp(f(v - max))));
    const sum = pairwiseSum(e, 0, e.length, true);
    return e.map((v) => f(v / sum));
  }

  async scores(img: Image3): Promise<Float32Array> {
    return AlphabetModel.softmax(await this.logits(img));
  }

  topK(scores: ArrayLike<number>, k = 3): LetterGuess[] {
    const order = Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b]! - scores[a]! || a - b);
    return order.slice(0, k).map((i) => ({ label: this.classNames[i]!.toUpperCase(), confidence: scores[i]! }));
  }
}

export interface AlphabetResult {
  timestamp: number;
  computedAt: number;
  handDetected: boolean;
  top: LetterGuess[];
  best: string | null;
  confidence: number;
  staticBest: string | null;
  motionOverride: string | null;
  uncertain: boolean;
  passesThreshold: boolean;
  moving: boolean;
  stable: boolean;
  progress: number;
  committed: string | null;
  inferMs: number;
  pointsPx: Float32Array | null;
  skeleton: Image3 | null;
}

const noHand = (timestamp: number, now: number): AlphabetResult => ({
  timestamp, computedAt: now, handDetected: false, top: [], best: null, confidence: 0, staticBest: null, motionOverride: null,
  uncertain: true, passesThreshold: false, moving: false, stable: false, progress: 0, committed: null, inferMs: 0, pointsPx: null, skeleton: null,
});

/** Per-stream temporal state (one per webcam), the body of upstream's camera loop. */
export class AlphabetStream {
  smoother = new OneEuroFilter();
  tracker = new MotionTracker();
  spelling = new SpellingBuffer();
  scoreHistory: Float32Array[] = [];

  constructor(readonly model: AlphabetModel, private readonly clock: () => number = () => performance.now() / 1000) {}

  async update(pointsPx: Float32Array | null, timestamp: number): Promise<AlphabetResult> {
    const start = performance.now();
    if (pointsPx === null) {
      this.scoreHistory = [];
      this.smoother.reset();
      this.tracker.reset();
      this.spelling.update(null, 0, false, false);
      return noHand(timestamp, this.clock());
    }
    const pts = this.smoother.apply(pointsPx, timestamp);
    this.tracker.update(pts);
    const skeleton = renderSkeleton(normalizeLandmarks(pts), this.model.size);
    this.scoreHistory.push(await this.model.scores(skeleton));
    if (this.scoreHistory.length > SMOOTHING_WINDOW) this.scoreHistory.shift();
    // np.mean(list_of_float32, axis=0): float32 row-by-row sum, then / n in float32
    const n = this.scoreHistory.length;
    const scores = new Float32Array(26);
    for (let i = 0; i < 26; i++) {
      let s = this.scoreHistory[0]![i]!;
      for (let r = 1; r < n; r++) s = f(s + this.scoreHistory[r]![i]!);
      scores[i] = f(s / n);
    }
    let arg = 0;
    for (let i = 1; i < 26; i++) if (scores[i]! > scores[arg]!) arg = i;
    let letter = this.model.classNames[arg]!;
    const confidence = scores[arg]!;
    const staticLetter = letter;
    const resolved = this.tracker.classify(letter);
    if (resolved && this.model.classNames.includes(resolved)) letter = resolved;
    const moving = this.tracker.isMoving();
    const committed = this.spelling.update(letter, confidence, true, moving);
    const progress = this.spelling.progress();
    const passes = confidence >= COMMIT_CONFIDENCE;
    return {
      timestamp,
      computedAt: this.clock(),
      handDetected: true,
      top: this.model.topK(scores),
      best: letter.toUpperCase(),
      confidence,
      staticBest: staticLetter.toUpperCase(),
      motionOverride: letter !== staticLetter ? letter.toUpperCase() : null,
      uncertain: confidence <= CONFIDENCE_FLOOR,
      passesThreshold: passes,
      moving,
      stable: progress >= 1.0 && passes && !moving,
      progress,
      committed: committed ? committed.toUpperCase() : null,
      inferMs: performance.now() - start,
      pointsPx: pts,
      skeleton,
    };
  }

  /** After a space/backspace/clear the same letter may be committed again (upstream). */
  resetRepeatGuard(): void {
    this.spelling.lastCommitted = null;
  }

  reset(): void {
    this.scoreHistory = [];
    this.smoother.reset();
    this.tracker.reset();
    this.spelling = new SpellingBuffer();
  }
}

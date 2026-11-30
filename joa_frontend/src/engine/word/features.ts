/**
 * Landmark features shared by training and the browser.
 * Line-by-line port of water_backend/app/gesturesign/features.py (GestureSign, MIT),
 * FEATURE_VERSION 2. The arithmetic is float64 in the same order as NumPy and the
 * result is rounded to float32 at the end, like `.astype(np.float32)`.
 * Checked against the upstream parity fixture (tests/unit/word-features.test.ts, 1e-4).
 */
import * as lm from './landmarks';
import type { Frames } from './landmarks';

export type FeatureSet = 'hands_pose' | 'hands_pose_lips';
export const FEATURE_VERSION = 2;

export interface Anchor {
  cx: number;
  cy: number;
  scale: number;
  yScale: number;
}

export const DEFAULT_ANCHOR: Anchor = { cx: 0.5, cy: 0.5, scale: 0.25, yScale: 0.25 };
export const MIN_SCALE = 1e-3;
export const FACE_RATIO_REF = 0.43;
export const FACE_RATIO_RANGE: readonly [number, number] = [0.2, 1.2];

export interface FeatureLayout {
  hand: number;
  pose: number;
  lips: number;
  nPos: number;
  nParts: number;
  frameDim: number;
  sequenceDim: number;
}

export function featureLayout(fs: FeatureSet): FeatureLayout {
  const hand = lm.N_HAND * 2;
  const pose = lm.POSE_UPPER.length * 2;
  const lips = fs === 'hands_pose_lips' ? lm.LIPS.length * 2 : 0;
  const nPos = 2 * hand + pose + lips;
  const nParts = lips ? 4 : 3;
  const frameDim = nPos + 2 * hand + nParts;
  return { hand, pose, lips, nPos, nParts, frameDim, sequenceDim: frameDim + nPos };
}

export const sequenceFeatureDim = (fs: FeatureSet): number => featureLayout(fs).sequenceDim;

const X = (f: Frames, t: number, p: number): number => f.data[lm.at(t, p, 0)]!;
const Y = (f: Frames, t: number, p: number): number => f.data[lm.at(t, p, 1)]!;

/** np.median over a plain array (mean of the two middle values for even length). */
export function median(values: number[]): number {
  const s = values.slice().sort((a, b) => a - b);
  const n = s.length;
  const m = n >> 1;
  return n % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

export function faceRatio(f: Frames): number | null {
  const ratios: number[] = [];
  for (let t = 0; t < f.T; t++) {
    const ex = (X(f, t, lm.pose(2)) + X(f, t, lm.pose(5))) / 2;
    const ey = (Y(f, t, lm.pose(2)) + Y(f, t, lm.pose(5))) / 2;
    const mx = (X(f, t, lm.pose(9)) + X(f, t, lm.pose(10))) / 2;
    const my = (Y(f, t, lm.pose(9)) + Y(f, t, lm.pose(10))) / 2;
    const hx = X(f, t, lm.pose(7)) - X(f, t, lm.pose(8));
    const hy = Y(f, t, lm.pose(7)) - Y(f, t, lm.pose(8));
    const vertical = Math.hypot(ex - mx, ey - my);
    const horizontal = Math.hypot(hx, hy);
    if (Number.isFinite(vertical) && Number.isFinite(horizontal) && horizontal > 1e-4) {
      ratios.push(vertical / horizontal);
    }
  }
  if (!ratios.length) return null;
  const r = median(ratios);
  return Math.min(Math.max(r, FACE_RATIO_RANGE[0]), FACE_RATIO_RANGE[1]);
}

export function computeAnchor(f: Frames): Anchor {
  const cxs: number[] = [];
  const cys: number[] = [];
  const widths: number[] = [];
  const L = lm.pose(lm.POSE_LEFT_SHOULDER);
  const R = lm.pose(lm.POSE_RIGHT_SHOULDER);
  for (let t = 0; t < f.T; t++) {
    const lx = X(f, t, L), ly = Y(f, t, L), rx = X(f, t, R), ry = Y(f, t, R);
    if (!(Number.isFinite(lx) && Number.isFinite(ly) && Number.isFinite(rx) && Number.isFinite(ry))) continue;
    cxs.push((lx + rx) / 2);
    cys.push((ly + ry) / 2);
    widths.push(Math.hypot(lx - rx, ly - ry));
  }
  let cx: number, cy: number, scale: number;
  if (widths.length) {
    scale = median(widths);
    if (!(scale > MIN_SCALE)) scale = DEFAULT_ANCHOR.scale;
    cx = median(cxs);
    cy = median(cys);
  } else {
    ({ cx, cy, scale } = DEFAULT_ANCHOR);
  }
  const ratio = faceRatio(f);
  const yScale = ratio !== null ? (scale * ratio) / FACE_RATIO_REF : scale;
  return { cx, cy, scale, yScale };
}

function partPresent(f: Frames, t: number, start: number, size: number): boolean {
  for (let i = 0; i < size; i++) if (Number.isFinite(X(f, t, start + i))) return true;
  return false;
}

function wristTravel(f: Frames, start: number): number {
  if (f.T < 2) return 0;
  const w = start + lm.HAND_WRIST;
  let total = 0;
  for (let t = 1; t < f.T; t++) {
    const step = Math.abs(X(f, t, w) - X(f, t - 1, w)) + Math.abs(Y(f, t, w) - Y(f, t - 1, w));
    if (!Number.isNaN(step)) total += step; // np.nansum
  }
  return total;
}

/** True when the left hand is the signing hand (seen in more frames; tie: travels further). */
export function leftIsDominant(f: Frames): boolean {
  let left = 0, right = 0;
  for (let t = 0; t < f.T; t++) {
    if (partPresent(f, t, lm.LEFT_HAND_START, lm.N_HAND)) left++;
    if (partPresent(f, t, lm.RIGHT_HAND_START, lm.N_HAND)) right++;
  }
  if (left !== right) return left > right;
  return wristTravel(f, lm.LEFT_HAND_START) > wristTravel(f, lm.RIGHT_HAND_START);
}

function indices(fs: FeatureSet, mirror: boolean): [number[], number[], number[]] {
  const left = Array.from({ length: lm.N_HAND }, (_, i) => lm.LEFT_HAND_START + i);
  const right = Array.from({ length: lm.N_HAND }, (_, i) => lm.RIGHT_HAND_START + i);
  const pose = (mirror ? lm.POSE_UPPER_MIRROR : lm.POSE_UPPER).map((i) => lm.pose(i));
  const lips = fs === 'hands_pose_lips' ? [...(mirror ? lm.LIPS_MIRROR : lm.LIPS)] : [];
  return mirror ? [left, right, [...pose, ...lips]] : [right, left, [...pose, ...lips]];
}

/**
 * Per-frame features [T, frameDim] (NaN zeroed, float64) and raw positions [T, nPos]
 * (with NaN, float64), as `_frames_features`.
 */
function framesFeatures(f: Frames, fs: FeatureSet, a: Anchor, mirror: boolean) {
  const L = featureLayout(fs);
  const [dominant, other, body] = indices(fs, mirror);
  const sign = mirror ? -1 : 1;
  const T = f.T;
  const features = new Float64Array(T * L.frameDim);
  const positions = new Float64Array(T * L.nPos);
  const nPose = lm.POSE_UPPER.length;

  for (let t = 0; t < T; t++) {
    const pRow = t * L.nPos;
    let k = 0;
    const put = (idx: number[]) => {
      for (const p of idx) {
        positions[pRow + k++] = ((X(f, t, p) - a.cx) / a.scale) * sign;
        positions[pRow + k++] = ((Y(f, t, p) - a.cy) / a.yScale) * 1.0;
      }
    };
    put(dominant);
    put(other);
    put(body);

    const fRow = t * L.frameDim;
    for (let j = 0; j < L.nPos; j++) features[fRow + j] = positions[pRow + j]!;

    // hand shape relative to the wrist, scaled by wrist -> middle MCP
    const local = (handOffset: number, outOffset: number) => {
      const wx = positions[pRow + handOffset + 2 * lm.HAND_WRIST]!;
      const wy = positions[pRow + handOffset + 2 * lm.HAND_WRIST + 1]!;
      const rx = positions[pRow + handOffset + 2 * lm.HAND_MIDDLE_MCP]! - wx;
      const ry = positions[pRow + handOffset + 2 * lm.HAND_MIDDLE_MCP + 1]! - wy;
      let size = Math.hypot(rx, ry);
      if (!(Number.isFinite(size) && size > 1e-6)) size = 1.0;
      for (let i = 0; i < lm.N_HAND; i++) {
        features[fRow + outOffset + 2 * i] = (positions[pRow + handOffset + 2 * i]! - wx) / size;
        features[fRow + outOffset + 2 * i + 1] = (positions[pRow + handOffset + 2 * i + 1]! - wy) / size;
      }
    };
    local(0, L.nPos);
    local(L.hand, L.nPos + L.hand);

    const anyFinite = (from: number, count: number) => {
      for (let i = 0; i < count; i++) if (Number.isFinite(positions[pRow + from + 2 * i]!)) return 1;
      return 0;
    };
    const pres = L.nPos + 2 * L.hand;
    features[fRow + pres] = anyFinite(0, lm.N_HAND);
    features[fRow + pres + 1] = anyFinite(L.hand, lm.N_HAND);
    features[fRow + pres + 2] = anyFinite(2 * L.hand, nPose);
    if (fs === 'hands_pose_lips') features[fRow + pres + 3] = anyFinite(2 * L.hand + L.pose, lm.LIPS.length);

    for (let j = 0; j < L.frameDim; j++) if (!Number.isFinite(features[fRow + j]!)) features[fRow + j] = 0; // nan_to_num
  }
  return { features, positions, layout: L };
}

/** Features for one [543, 3] frame (anchored on itself unless an anchor/mirror is given). */
export function frameFeatures(frame: Float32Array, fs: FeatureSet, anchor?: Anchor, mirror?: boolean): Float32Array {
  const f: Frames = { T: 1, data: frame };
  const { features } = framesFeatures(f, fs, anchor ?? computeAnchor(f), mirror ?? leftIsDominant(f));
  return Float32Array.from(features);
}

/** Features for a [T, 543, 3] sequence: per-frame features plus velocity, [T, 460]. */
export function sequenceFeatures(f: Frames, fs: FeatureSet): Float32Array {
  const L = featureLayout(fs);
  const T = f.T;
  if (T === 0) return new Float32Array(0);
  const { features, positions } = framesFeatures(f, fs, computeAnchor(f), leftIsDominant(f));
  const out = new Float32Array(T * L.sequenceDim);
  for (let t = 0; t < T; t++) {
    const o = t * L.sequenceDim;
    for (let j = 0; j < L.frameDim; j++) out[o + j] = features[t * L.frameDim + j]!;
    for (let j = 0; j < L.nPos; j++) {
      let v = 0;
      if (t > 0) {
        const cur = positions[t * L.nPos + j]!;
        const prev = positions[(t - 1) * L.nPos + j]!;
        if (Number.isFinite(cur) && Number.isFinite(prev)) v = cur - prev;
      }
      out[o + L.frameDim + j] = v;
    }
  }
  return out;
}

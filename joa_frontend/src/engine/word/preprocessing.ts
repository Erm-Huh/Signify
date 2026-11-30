/**
 * Landmarks -> model input, the live/upload path of water_backend/app/preprocessing.py
 * (`landmarks_to_features`): trim to the span with a hand, resample, fit to <= maxFrames,
 * sequence features, and the browser's "partial view" rule.
 */
import * as lm from './landmarks';
import type { Frames } from './landmarks';
import { sequenceFeatures, type FeatureSet } from './features';
import { fitLength, resample } from './resample';

export const LONG_SIGN_SECONDS = 4.0;
const IN_VIEW_MIN = -0.02;
const IN_VIEW_MAX = 1.02;

export class VideoError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
  }
}

export interface PreparedInput {
  features: Float32Array;
  T: number;
  partialView: boolean;
  stats: Record<string, number>;
  warnings: string[];
}

const handPresent = (f: Frames, t: number): boolean =>
  Number.isFinite(f.data[lm.at(t, lm.LEFT_HAND_START, 0)]!) || Number.isFinite(f.data[lm.at(t, lm.RIGHT_HAND_START, 0)]!);

function shouldersInView(f: Frames, t: number): boolean {
  for (const idx of [lm.POSE_LEFT_SHOULDER, lm.POSE_RIGHT_SHOULDER]) {
    for (const c of [0, 1]) {
      const v = f.data[lm.at(t, lm.pose(idx), c)]!;
      if (!(v >= IN_VIEW_MIN && v <= IN_VIEW_MAX)) return false; // NaN -> not in view
    }
  }
  return true;
}

export function landmarksToFeatures(
  f: Frames,
  fps: number,
  opts: { featureSet: FeatureSet; modelFps: number; minFrames: number; maxFrames: number },
): PreparedInput {
  let first = -1, last = -1, withHands = 0;
  for (let t = 0; t < f.T; t++) {
    if (handPresent(f, t)) {
      if (first < 0) first = t;
      last = t;
      withHands++;
    }
  }
  if (first < 0) {
    throw new VideoError('no_hands_detected', 'No hands were detected. Make sure your hands and upper body are visible and well lit.');
  }
  const segT = last - first + 1;
  const segment: Frames = { T: segT, data: f.data.subarray(first * lm.FRAME_SIZE, (last + 1) * lm.FRAME_SIZE) };
  const segSeconds = segT / fps;

  const resampled = resample({ T: segT, D: lm.FRAME_SIZE, data: segment.data }, fps, opts.modelFps);
  if (resampled.T < opts.minFrames) {
    throw new VideoError('sign_too_short', `Hands were visible for only ${segSeconds.toFixed(2)} s; at least ${(opts.minFrames / opts.modelFps).toFixed(2)} s of signing is needed.`);
  }
  const fitted = fitLength(resampled, opts.maxFrames);
  const features = sequenceFeatures({ T: fitted.T, data: fitted.data }, opts.featureSet);

  let handFrames = 0, outOfView = 0;
  for (let t = 0; t < segT; t++) {
    if (!handPresent(segment, t)) continue;
    handFrames++;
    if (!shouldersInView(segment, t)) outOfView++;
  }
  const partialView = outOfView > handFrames / 2;
  const warnings: string[] = [];
  if (partialView) warnings.push('Signer is only partly in view (shoulders not visible in most frames).');
  if (segSeconds > LONG_SIGN_SECONDS) warnings.push(`Signing spans ${segSeconds.toFixed(1)} s; the model recognises ONE isolated sign.`);
  return {
    features,
    T: fitted.T,
    partialView,
    stats: { frames_processed: f.T, frames_with_hands: withHands, model_frames: fitted.T },
    warnings,
  };
}

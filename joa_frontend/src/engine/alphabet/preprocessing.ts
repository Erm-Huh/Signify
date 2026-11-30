/**
 * Detected hand -> model input. Port of water_backend/app/asl_alphabet/preprocessing.py
 * (upstream MediaPipe-ASL-sign-language-recognition, MIT, commit 45ff2c0e).
 *
 * Arithmetic follows NumPy 1.26 (the pinned backend version): float32 arrays combined with
 * Python floats stay float32 (value-based casting), so every step is rounded with fround.
 * Drawing uses the cv2 port in cv-raster.ts so the 96x96 skeleton is pixel-identical.
 */
import { downscale2xArea, filledCircleAA, lineAA1, newImage, type Image3 } from './cv-raster';

export const CANVAS_SIZE = 192;
export const REFERENCE_CANVAS = 400;
export const HAND_FILL = 0.7;
export const MODEL_INPUT_SIZE = 96;
export const NUM_LANDMARKS = 21;

const f = Math.fround;
type RGB = readonly [number, number, number];
const WHITE: RGB = [224, 224, 224];
const RED: RGB = [255, 48, 48], PEACH: RGB = [255, 229, 180], PURPLE: RGB = [128, 64, 128];
const YELLOW: RGB = [255, 204, 0], GREEN: RGB = [48, 255, 48], BLUE: RGB = [21, 101, 192], GRAY: RGB = [128, 128, 128];

// Insertion order of the Python dicts = draw order.
const LANDMARK_STYLE: [number, RGB, number][] = [
  [0, RED, 5], [1, RED, 5], [5, RED, 5], [9, RED, 5], [13, RED, 5], [17, RED, 5],
  [2, PEACH, 5], [3, PEACH, 5], [4, PEACH, 5],
  [6, PURPLE, 5], [7, PURPLE, 5], [8, PURPLE, 5],
  [10, YELLOW, 5], [11, YELLOW, 5], [12, YELLOW, 5],
  [14, GREEN, 5], [15, GREEN, 5], [16, GREEN, 5],
  [18, BLUE, 5], [19, BLUE, 5], [20, BLUE, 5],
];
const CONNECTION_STYLE: [number, number, RGB, number][] = [
  [0, 1, GRAY, 3], [0, 5, GRAY, 3], [0, 17, GRAY, 3],
  [5, 9, GRAY, 3], [9, 13, GRAY, 3], [13, 17, GRAY, 3],
  [1, 2, PEACH, 2], [2, 3, PEACH, 2], [3, 4, PEACH, 2],
  [5, 6, PURPLE, 2], [6, 7, PURPLE, 2], [7, 8, PURPLE, 2],
  [9, 10, YELLOW, 2], [10, 11, YELLOW, 2], [11, 12, YELLOW, 2],
  [13, 14, GREEN, 2], [14, 15, GREEN, 2], [15, 16, GREEN, 2],
  [17, 18, BLUE, 2], [18, 19, BLUE, 2], [19, 20, BLUE, 2],
];
export const HAND_CONNECTIONS: readonly [number, number][] = CONNECTION_STYLE.map(([a, b]) => [a, b]);

/** Python round(): half to even. */
const pyRound = (v: number): number => {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};
const scaled = (value: number, canvas: number, minimum = 1): number => Math.max(minimum, pyRound((value * canvas) / REFERENCE_CANVAS));

/** (21, 2) float32 pixel points, interleaved [x0, y0, x1, y1, ...]. */
export type Points = Float32Array;

/** MediaPipe normalised landmarks -> real pixel units (float32), as landmarks_to_pixels. */
export function landmarksToPixels(landmarks: readonly { x: number; y: number }[], width: number, height: number): Points {
  const out = new Float32Array(NUM_LANDMARKS * 2);
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    out[2 * i] = landmarks[i]!.x * width;
    out[2 * i + 1] = landmarks[i]!.y * height;
  }
  return out;
}

/** Centre the hand and scale its bounding box to HAND_FILL of the canvas, aspect preserved. */
export function normalizeLandmarks(px: Points): Points {
  const n = px.length / 2;
  let lox = Infinity, loy = Infinity, hix = -Infinity, hiy = -Infinity;
  for (let i = 0; i < n; i++) {
    lox = Math.min(lox, px[2 * i]!); hix = Math.max(hix, px[2 * i]!);
    loy = Math.min(loy, px[2 * i + 1]!); hiy = Math.max(hiy, px[2 * i + 1]!);
  }
  const ex = f(hix - lox), ey = f(hiy - loy);
  let box = Math.max(ex, ey) / HAND_FILL; // Python float (float64)
  if (box <= 0) box = 1.0;
  const box32 = f(box);
  const half = f(box / 2.0);
  const ox = f(f(lox + f(ex / 2)) - half);
  const oy = f(f(loy + f(ey / 2)) - half);
  const out = new Float32Array(px.length);
  for (let i = 0; i < n; i++) {
    out[2 * i] = f(f(px[2 * i]! - ox) / box32);
    out[2 * i + 1] = f(f(px[2 * i + 1]! - oy) / box32);
  }
  return out;
}

/** Draw normalised landmarks as a skeleton; returns size x size RGB uint8 (interleaved). */
export function renderSkeleton(norm: Points, size = MODEL_INPUT_SIZE, canvasSize = CANVAS_SIZE): Image3 {
  const canvas = newImage(canvasSize, canvasSize);
  // np.rint(float32 * int) -> half-to-even on the float32 product
  const pts = Array.from({ length: norm.length }, (_, i) => {
    const v = f(norm[i]! * canvasSize);
    const r = Math.round(v);
    return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  });
  for (const [a, b, color, thickness] of CONNECTION_STYLE) {
    if (scaled(thickness, canvasSize) !== 1) throw new Error('only thickness-1 AA lines are ported (CANVAS_SIZE changed?)');
    lineAA1(canvas, pts[2 * a]!, pts[2 * a + 1]!, pts[2 * b]!, pts[2 * b + 1]!, color);
  }
  for (const [idx, color, radius] of LANDMARK_STYLE) {
    const r = scaled(radius, canvasSize);
    const border = Math.max(r + 1, Math.trunc(r * 1.2));
    filledCircleAA(canvas, pts[2 * idx]!, pts[2 * idx + 1]!, border, WHITE);
    filledCircleAA(canvas, pts[2 * idx]!, pts[2 * idx + 1]!, r, color);
  }
  if (size === canvasSize) return canvas;
  if (canvasSize !== 2 * size) throw new Error('only the exact 2x INTER_AREA downscale is ported');
  return downscale2xArea(canvas);
}

/** model_input: batch axis, float32 0-255 (the model has its own Rescaling layer). */
export function modelInput(img: Image3): Float32Array {
  return Float32Array.from(img.data);
}

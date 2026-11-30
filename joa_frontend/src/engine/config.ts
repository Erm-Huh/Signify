/**
 * Asset locations and runtime switches. Everything is served from this site (no CDN):
 * scripts/prepare-assets.mjs copies/downloads the files into public/generated/ at build time.
 */
export const LETTERS_ENABLED: boolean = import.meta.env.VITE_ENABLE_LETTERS === '1';

/** Absolute URL of a generated asset (works under /Signify/joa_frontend/ on Pages and on localhost). */
export function assetUrl(path: string): string {
  return new URL(`${import.meta.env.BASE_URL}generated/${path}`, self.location.origin).toString();
}

export const ASSETS = {
  wordModel: 'models/model.onnx',
  wordMeta: 'models/model-meta.json',
  wordLabels: 'models/labels.json',
  alphabetModel: 'models/alphabet/asl_cnn_model.onnx',
  alphabetClasses: 'models/alphabet/class_names.txt',
  holisticTask: 'mediapipe/holistic_landmarker.task',
  handTask: 'mediapipe/hand_landmarker.task',
  mediapipeWasm: 'mediapipe/wasm',
  ortWasm: 'ort/',
} as const;

/** Seconds on a clock shared by the page and every worker (performance.now() origins differ). */
export const nowS = (): number => (performance.timeOrigin + performance.now()) / 1000;

/** Python live path: frames are downscaled so the long side is <= 640 px before MediaPipe. */
export const MAX_FRAME_SIDE = 640;

export type ExecutionProvider = 'wasm' | 'webgpu';
export type Delegate = 'GPU' | 'CPU';

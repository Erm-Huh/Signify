/**
 * One MediaPipe graph per worker (two instances run in parallel):
 *   kind 'holistic' -> word model input: raw (unmirrored) frame, 543x3 Kaggle layout, NaN missing
 *   kind 'hand'     -> letter model input: MIRRORED frame, 1 hand, pixel units of the ORIGINAL frame
 * matching water_backend (preprocessing.frame_to_landmarks / HandDetector.detect after cv2.flip).
 * Results go straight to the recognition worker over a MessagePort; the page only gets acks.
 */
import { FilesetResolver, HandLandmarker, HolisticLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision';
import { MAX_FRAME_SIDE, type Delegate } from './config';
import * as lm from './word/landmarks';

type Kind = 'holistic' | 'hand';
interface InitMsg { type: 'init'; kind: Kind; wasmBase: string; modelUrl: string; delegate: Delegate; port: MessagePort; swapHands?: boolean; minHandConfidence?: number }
interface FrameMsg { type: 'frame'; bitmap: ImageBitmap; t: number; width: number; height: number }

let kind: Kind;
let port: MessagePort;
let holistic: HolisticLandmarker | null = null;
let hands: HandLandmarker | null = null;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let lastTsMs = -1;
let swapHands = false;
const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

/** Holistic hand-landmark confidence; see docs/BROWSER_MIGRATION.md (validated against Python). */
export const HOLISTIC_MIN_HAND_CONFIDENCE = 0.5;

async function create(msg: InitMsg, delegate: Delegate) {
  const fileset = await FilesetResolver.forVisionTasks(msg.wasmBase, true);
  const baseOptions = { modelAssetPath: msg.modelUrl, delegate };
  if (msg.kind === 'holistic') {
    // legacy Python Holistic defaults: detection / tracking 0.5
    holistic = await HolisticLandmarker.createFromOptions(fileset, {
      baseOptions, runningMode: 'VIDEO', minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minHandLandmarksConfidence: msg.minHandConfidence ?? HOLISTIC_MIN_HAND_CONFIDENCE,
    });
  } else {
    // upstream realtime_translator: max_num_hands=1, detection 0.5, tracking 0.5
    hands = await HandLandmarker.createFromOptions(fileset, {
      baseOptions, runningMode: 'VIDEO', numHands: 1, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
  }
}

/** WebGL renderer in this worker, e.g. "ANGLE (Apple, Apple M1, OpenGL 4.1)" or "SwiftShader". */
function glRenderer(): string {
  try {
    const gl = new OffscreenCanvas(1, 1).getContext('webgl2') as WebGL2RenderingContext | null;
    if (!gl) return 'none';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
  } catch {
    return 'none';
  }
}
const SOFTWARE_GL = /swiftshader|llvmpipe|software|softpipe|microsoft basic render/i;

let initMsg: InitMsg | null = null;
let delegateUsed: Delegate = 'GPU';
let slowGpuFrames = 0;

async function init(msg: InitMsg) {
  kind = msg.kind;
  port = msg.port;
  swapHands = !!msg.swapHands;
  initMsg = msg;
  const start = performance.now();
  let delegate = msg.delegate;
  const renderer = glRenderer();
  // Software WebGL makes the GPU delegate far slower than the CPU one (35 s first frame measured).
  if (delegate === 'GPU' && (renderer === 'none' || SOFTWARE_GL.test(renderer))) delegate = 'CPU';
  try {
    await create(msg, delegate);
  } catch (e) {
    if (delegate !== 'GPU') throw e;
    delegate = 'CPU'; // no WebGL2 in workers (older Safari) or GPU init failed
    await create(msg, delegate);
  }
  delegateUsed = delegate;
  post({ type: 'ready', kind, delegate, renderer, loadMs: performance.now() - start });
}

/** GPU frames that keep taking > 400 ms (after warm-up) -> rebuild the graph on the CPU delegate. */
async function maybeFallBack(ms: number, frameNo: number) {
  if (delegateUsed !== 'GPU' || !initMsg || frameNo < 3) return;
  slowGpuFrames = ms > 400 ? slowGpuFrames + 1 : 0;
  if (slowGpuFrames < 5) return;
  delegateUsed = 'CPU';
  holistic?.close(); hands?.close(); holistic = hands = null;
  await create(initMsg, 'CPU');
  lastTsMs += 1;
  post({ type: 'delegate', kind, delegate: 'CPU', reason: 'GPU frames too slow' });
}
let frames = 0;

/** Draw the frame (downscaled to <= 640 px, optionally mirrored) onto the worker canvas. */
function draw(bitmap: ImageBitmap, mirror: boolean): OffscreenCanvas {
  const scale = Math.min(1, MAX_FRAME_SIDE / Math.max(bitmap.width, bitmap.height));
  const w = Math.round(bitmap.width * scale), h = Math.round(bitmap.height * scale);
  if (!canvas || canvas.width !== w || canvas.height !== h) {
    canvas = new OffscreenCanvas(w, h);
    ctx = canvas.getContext('2d', { willReadFrequently: false })!;
  }
  ctx!.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? w : 0, 0);
  ctx!.drawImage(bitmap, 0, 0, w, h);
  return canvas;
}

function put(out: Float32Array, start: number, size: number, pts: NormalizedLandmark[] | undefined) {
  if (!pts) return;
  const n = Math.min(size, pts.length);
  for (let i = 0; i < n; i++) {
    const o = (start + i) * 3;
    out[o] = pts[i]!.x; out[o + 1] = pts[i]!.y; out[o + 2] = pts[i]!.z;
  }
}

function onFrame(msg: FrameMsg) {
  const tsMs = Math.max(lastTsMs + 1, Math.round(msg.t * 1000)); // MediaPipe needs strictly increasing timestamps
  lastTsMs = tsMs;
  const start = performance.now();
  try {
    if (kind === 'holistic' && holistic) {
      const res = holistic.detectForVideo(draw(msg.bitmap, false), tsMs);
      const out = lm.emptyFrame();
      put(out, lm.FACE_START, lm.N_FACE, res.faceLandmarks[0]); // 478 with iris -> first 468 (only lips are used)
      put(out, swapHands ? lm.RIGHT_HAND_START : lm.LEFT_HAND_START, lm.N_HAND, res.leftHandLandmarks[0]);
      put(out, lm.POSE_START, lm.N_POSE, res.poseLandmarks[0]);
      put(out, swapHands ? lm.LEFT_HAND_START : lm.RIGHT_HAND_START, lm.N_HAND, res.rightHandLandmarks[0]);
      const ms = performance.now() - start;
      port.postMessage({ type: 'holistic', t: msg.t, landmarks: out, width: msg.width, height: msg.height, ms }, [out.buffer]);
      post({ type: 'done', kind, ms });
      void maybeFallBack(ms, ++frames);
    } else if (kind === 'hand' && hands) {
      const res = hands.detectForVideo(draw(msg.bitmap, true), tsMs);
      const first = res.landmarks[0];
      let px: Float32Array | null = null;
      if (first) {
        // landmarks_to_pixels with the ORIGINAL frame size (HandDetector.detect keeps upstream's pixel units)
        px = new Float32Array(42);
        for (let i = 0; i < 21; i++) { px[2 * i] = first[i]!.x * msg.width; px[2 * i + 1] = first[i]!.y * msg.height; }
      }
      const ms = performance.now() - start;
      port.postMessage({ type: 'hand', t: msg.t, px, width: msg.width, height: msg.height, ms }, px ? [px.buffer] : []);
      post({ type: 'done', kind, ms });
      void maybeFallBack(ms, ++frames);
    }
  } catch (e) {
    post({ type: 'error', kind, error: String(e) });
  } finally {
    msg.bitmap.close();
  }
}

self.onmessage = (ev: MessageEvent) => {
  const m = ev.data;
  if (m.type === 'init') init(m).catch((e) => post({ type: 'error', kind: m.kind, fatal: true, error: String(e) }));
  else if (m.type === 'frame') onFrame(m);
  else if (m.type === 'reset') lastTsMs = Math.max(lastTsMs, 0);
};

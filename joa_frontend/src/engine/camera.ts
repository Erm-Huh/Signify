/**
 * Webcam capture (replaces cv2.VideoCapture). Frames never leave the device: each one is
 * turned into an ImageBitmap and transferred to a vision worker on this page.
 */
export interface CameraFrame {
  t: number; // seconds, shared clock (see config.nowS)
  width: number;
  height: number;
}

export class CameraError extends Error {
  constructor(readonly code: 'denied' | 'missing' | 'busy' | 'insecure' | 'unsupported' | 'other', message: string) {
    super(message);
  }
}

export async function openCamera(video: HTMLVideoElement): Promise<MediaStream> {
  if (!window.isSecureContext) throw new CameraError('insecure', 'The camera needs a secure page (https:// or localhost).');
  if (!navigator.mediaDevices?.getUserMedia) throw new CameraError('unsupported', 'This browser cannot use the camera.');
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      // 640x480 matches the Python live path (frames <= 640 px; the letter filter works in pixels)
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } },
    });
  } catch (e) {
    const name = (e as DOMException)?.name;
    if (name === 'NotAllowedError' || name === 'SecurityError') throw new CameraError('denied', 'Camera access is blocked. Allow the camera for this site in the browser’s address bar, then try again.');
    if (name === 'NotFoundError' || name === 'OverconstrainedError') throw new CameraError('missing', 'No camera was found on this device.');
    if (name === 'NotReadableError' || name === 'AbortError') throw new CameraError('busy', 'The camera is in use by another app. Close it and try again.');
    throw new CameraError('other', `Could not start the camera (${name || e}).`);
  }
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  // Never wait forever: some engines leave play() pending, or fired loadedmetadata before we listen.
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  await Promise.race([video.play().catch(() => undefined), sleep(3000)]);
  if (video.readyState < 1 || !video.videoWidth) {
    await Promise.race([new Promise((r) => video.addEventListener('loadedmetadata', r, { once: true })), sleep(10_000)]);
  }
  return stream;
}

export function stopCamera(video: HTMLVideoElement, stream: MediaStream | null): void {
  stream?.getTracks().forEach((t) => t.stop()); // the camera light goes off
  video.pause();
  video.srcObject = null;
}

/** Calls `onFrame` once per new video frame (requestVideoFrameCallback, rAF fallback). */
export function pumpFrames(video: HTMLVideoElement, onFrame: (f: CameraFrame) => void): () => void {
  let stopped = false;
  let last = 0;
  const emit = (ts: number) => {
    let t = (performance.timeOrigin + ts) / 1000;
    if (t <= last) t = last + 1e-4;
    last = t;
    onFrame({ t, width: video.videoWidth, height: video.videoHeight });
  };
  const v = video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { captureTime?: number; mediaTime: number }) => void) => number };
  if (typeof v.requestVideoFrameCallback === 'function') {
    const cb = (now: number, meta: { captureTime?: number }) => {
      if (stopped) return;
      if (video.videoWidth) emit(meta.captureTime ?? now);
      v.requestVideoFrameCallback!(cb);
    };
    v.requestVideoFrameCallback(cb);
  } else {
    let lastTime = -1;
    const raf = (now: number) => {
      if (stopped) return;
      if (video.videoWidth && video.currentTime !== lastTime) { lastTime = video.currentTime; emit(now); }
      requestAnimationFrame(raf);
    };
    requestAnimationFrame(raf);
  }
  return () => { stopped = true; };
}

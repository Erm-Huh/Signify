/**
 * Validation harness (dev builds only): run the browser vision workers on exactly the frames
 * the Python reference processed (same clip, same timestamps), return the raw landmarks.
 *   window.signifyValidate({ clip, times, kind, delegate }) -> { frames, renderer, delegate, ms }
 */
import { ASSETS, assetUrl, type Delegate } from './config';
import { FRAME_SIZE } from './word/landmarks';

const log = (s: string) => { document.getElementById('log')!.textContent = s; };

async function seek(video: HTMLVideoElement, t: number): Promise<void> {
  await new Promise<void>((resolve) => {
    video.addEventListener('seeked', () => resolve(), { once: true });
    video.currentTime = t;
  });
}

async function run(opts: { clip: string; times: number[]; kind: 'holistic' | 'hand'; delegate?: Delegate; frameDt?: number; minHandConfidence?: number }) {
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  video.src = assetUrl(`validation/${opts.clip}`);
  await new Promise((r, j) => { video.onloadeddata = r; video.onerror = () => j(new Error('cannot load ' + opts.clip)); });
  const worker = new Worker(new URL('./vision.worker.ts', import.meta.url), { type: 'module' });
  const ch = new MessageChannel();
  const results: any[] = [];
  let resolveFrame: ((m: any) => void) | null = null;
  ch.port2.onmessage = (ev) => { resolveFrame?.(ev.data); };
  const ready = await new Promise<any>((resolve, reject) => {
    worker.onmessage = (ev) => {
      if (ev.data.type === 'ready') resolve(ev.data);
      else if (ev.data.type === 'error') reject(new Error(ev.data.error));
    };
    worker.postMessage({ type: 'init', kind: opts.kind, wasmBase: assetUrl(ASSETS.mediapipeWasm),
      modelUrl: assetUrl(opts.kind === 'holistic' ? ASSETS.holisticTask : ASSETS.handTask), delegate: opts.delegate ?? 'CPU', port: ch.port1, minHandConfidence: opts.minHandConfidence }, [ch.port1]);
  });
  const half = (opts.frameDt ?? 1 / 30) / 2;
  const started = performance.now();
  for (const [i, t] of opts.times.entries()) {
    await seek(video, t + half * 0.5); // inside the frame that starts at t
    const bitmap = await createImageBitmap(video);
    const done = new Promise<any>((r) => { resolveFrame = r; });
    worker.postMessage({ type: 'frame', bitmap, t, width: video.videoWidth, height: video.videoHeight }, [bitmap]);
    const m = await done;
    results.push(opts.kind === 'holistic'
      ? Array.from(m.landmarks as Float32Array, (v) => (Number.isFinite(v) ? v : null))
      : m.px ? Array.from(m.px as Float32Array) : null);
    if (i % 10 === 0) log(`${opts.clip} ${opts.kind}: ${i + 1}/${opts.times.length}`);
  }
  worker.terminate();
  log(`${opts.clip} ${opts.kind}: done`);
  return { frames: results, frameSize: FRAME_SIZE, width: video.videoWidth, height: video.videoHeight, delegate: ready.delegate, renderer: ready.renderer, ms: performance.now() - started };
}

(window as any).signifyValidate = run;
log('ready');

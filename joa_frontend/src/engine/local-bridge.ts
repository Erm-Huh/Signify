/**
 * In-browser replacement for the laptop bridge (ws://localhost:8765). Same surface as the
 * WebSocket the pages already use, same messages as Blake_frontend/server/ws_bridge.py:
 *
 *   bridge -> page  {type:"hello"}  {type:"state",...}  {type:"error"}  (+ {type:"loading"})
 *   page -> bridge  {type:"cmd", cmd}  {type:"debug", on}  ({type:"tts"} -> tts_error: no server voice)
 *
 * Instead of JPEG preview frames, the page shows `bridge.video` (the live <video>).
 * Nothing is uploaded: camera frames go to the vision workers on this page only.
 */
import { ASSETS, LETTERS_ENABLED, assetUrl, type Delegate, type ExecutionProvider } from './config';
import { CameraError, openCamera, pumpFrames, stopCamera } from './camera';

export interface LocalBridgeOptions {
  video?: HTMLVideoElement;
  ep?: ExecutionProvider;
  delegate?: Delegate;
  letters?: boolean;
  /** Swap Holistic left/right hands (only for validating the convention; default off). */
  swapHands?: boolean;
}

type Listener = ((ev: any) => void) | null;
const CONNECTING = 0, OPEN = 1, CLOSED = 3;
/** Upper bound for one MediaPipe worker to download its files and start (slow mobile networks included). */
const GRAPH_TIMEOUT_MS = 180_000;

interface Graph { worker: Worker; busy: boolean; ready: boolean; kind: 'holistic' | 'hand'; sent: number; skipped: number }

export class LocalBridge {
  static readonly CONNECTING = CONNECTING;
  static readonly OPEN = OPEN;
  static readonly CLOSED = CLOSED;
  readonly CONNECTING = CONNECTING;
  readonly OPEN = OPEN;
  readonly CLOSED = CLOSED;
  readyState = CONNECTING;
  binaryType = 'blob';
  onopen: Listener = null;
  onmessage: Listener = null;
  onclose: Listener = null;
  onerror: Listener = null;
  readonly video: HTMLVideoElement;
  readonly letters: boolean;
  readonly startedAt = performance.now();

  private recog: Worker;
  private graphs: Graph[] = [];
  private stream: MediaStream | null = null;
  private stopPump: (() => void) | null = null;
  private paused = false;
  private closed = false;
  private camLoadMs: number | null = null;
  private readyInfo: any = null;

  constructor(private readonly opts: LocalBridgeOptions = {}) {
    this.video = opts.video ?? document.createElement('video');
    this.video.setAttribute('playsinline', '');
    this.video.muted = true;
    this.letters = (opts.letters ?? true) && LETTERS_ENABLED;
    this.recog = new Worker(new URL('./recognition.worker.ts', import.meta.url), { type: 'module', name: 'signify-recognition' });
    void this.start();
  }

  private emit(msg: unknown): void {
    if (this.closed) return;
    this.onmessage?.({ data: JSON.stringify(msg) });
    // Same message as a page event (for how.html's viewer and the end-to-end tests); never leaves the page.
    window.dispatchEvent(new CustomEvent('signify-message', { detail: msg }));
  }

  private async start(): Promise<void> {
    try {
      this.emit({ type: 'loading', stage: 'models', detail: 'Loading the sign models (the first visit downloads about 50 MB; after that they load from the browser cache)…' });
      const hol = new MessageChannel();
      const hand = this.letters ? new MessageChannel() : null;
      const recogReady = new Promise<any>((resolve, reject) => {
        this.recog.onmessage = (ev) => {
          const m = ev.data;
          if (m.type === 'ready') resolve(m);
          else if (m.type === 'error' && m.fatal) reject(new Error(m.error));
          else this.fromRecognition(m);
        };
        this.recog.onerror = (e) => reject(new Error(e.message || 'recognition worker failed'));
      });
      this.recog.postMessage({ type: 'init', ep: this.opts.ep ?? 'wasm', letters: this.letters, holisticPort: hol.port1, handPort: hand?.port1 ?? null },
        [hol.port1, ...(hand ? [hand.port1] : [])]);
      const graphs = [this.graph('holistic', ASSETS.holisticTask, hol.port2)];
      if (hand) graphs.push(this.graph('hand', ASSETS.handTask, hand.port2));
      const [info, ...g] = await Promise.all([recogReady, ...graphs]);
      this.readyInfo = { ...info, graphs: g };
      this.recog.onmessage = (ev) => this.fromRecognition(ev.data);
      this.emit({ type: 'loading', stage: 'camera', detail: 'Models ready. Starting the camera… Allow it when your browser asks.' });
      await this.openCamera();
      this.readyState = OPEN;
      this.onopen?.({});
      this.emit({ ...this.readyInfo, type: 'hello', tts: null, engine: 'browser', camera_ms: this.camLoadMs });
    } catch (e) {
      const msg = e instanceof CameraError ? e.message : `The sign models could not start: ${String((e as Error)?.message ?? e)}`;
      this.readyState = OPEN; // stay "connected" so the page shows the error instead of retrying in a loop
      this.onopen?.({});
      this.emit({ ...(this.readyInfo ?? {}), type: 'hello', tts: null, engine: 'browser' });
      this.emit({ type: 'error', error: msg, code: e instanceof CameraError ? e.code : 'models' });
    }
  }

  private graph(kind: 'holistic' | 'hand', model: string, port: MessagePort): Promise<any> {
    const worker = new Worker(new URL('./vision.worker.ts', import.meta.url), { type: 'module', name: `signify-${kind}` });
    const g: Graph = { worker, busy: false, ready: false, kind, sent: 0, skipped: 0 };
    this.graphs.push(g);
    return new Promise((resolve, reject) => {
      // A worker that never answers (e.g. a WebGL stall) becomes an error on the page, not an endless spinner.
      const timer = setTimeout(() => reject(new Error(`${kind}: MediaPipe did not start within ${GRAPH_TIMEOUT_MS / 1000} s`)), GRAPH_TIMEOUT_MS);
      worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'ready') { clearTimeout(timer); g.ready = true; this.emit({ type: 'loading', stage: `${kind}-ready`, detail: 'Hand tracking ready…' }); resolve(m); }
        else if (m.type === 'done') g.busy = false;
        else if (m.type === 'delegate') console.info('[signify]', kind, 'switched to the', m.delegate, 'delegate:', m.reason);
        else if (m.type === 'error') {
          g.busy = false;
          if (m.fatal) reject(new Error(`${kind}: ${m.error}`));
          else console.warn('[signify]', kind, m.error);
        }
      };
      worker.onerror = (e) => reject(new Error(`${kind} worker: ${e.message}`));
      worker.postMessage({ type: 'init', kind, wasmBase: assetUrl(ASSETS.mediapipeWasm), modelUrl: assetUrl(model), delegate: this.opts.delegate ?? 'GPU', port, swapHands: this.opts.swapHands }, [port]);
    });
  }

  private async openCamera(): Promise<void> {
    const s = performance.now();
    this.stream = await openCamera(this.video);
    this.camLoadMs = Math.round(performance.now() - s);
    this.stopPump = pumpFrames(this.video, (f) => {
      if (this.paused) return;
      for (const g of this.graphs) {
        if (!g.ready) continue;
        if (g.busy) { g.skipped++; continue; } // latest frame only: drop while the graph is busy
        g.busy = true;
        g.sent++;
        createImageBitmap(this.video).then(
          (bitmap) => g.worker.postMessage({ type: 'frame', bitmap, t: f.t, width: f.width, height: f.height }, [bitmap]),
          () => { g.busy = false; },
        );
      }
    });
  }

  private fromRecognition(m: any): void {
    if (m.type === 'state') {
      const skel = m.debug?.skeleton_rgb;
      if (skel) {
        m.debug.skeleton_url = rgbToDataUrl(skel.width, skel.height, skel.data);
        delete m.debug.skeleton_rgb;
      }
      if (m.metrics) m.metrics.camera = { width: this.video.videoWidth, height: this.video.videoHeight, open_ms: this.camLoadMs, dropped: Object.fromEntries(this.graphs.map((g) => [g.kind, g.skipped])) };
    }
    this.emit(m);
  }

  send(data: string): void {
    if (this.readyState !== OPEN) throw new Error('LocalBridge is not open yet');
    let m: any;
    try { m = JSON.parse(data); } catch { return; }
    if (m.type === 'cmd') {
      if (m.cmd === 'pause') void this.setPaused(true);
      else if (m.cmd === 'resume') void this.setPaused(false);
      this.recog.postMessage({ type: 'cmd', cmd: m.cmd });
    } else if (m.type === 'debug') {
      this.recog.postMessage({ type: 'debug', on: !!m.on });
    } else if (m.type === 'tts') {
      // ElevenLabs needs a secret key, so it only exists behind the laptop bridge.
      this.emit({ type: 'tts_error', id: m.id, error: 'server voice is not available in the browser engine' });
    }
  }

  /** Privacy pause: release the webcam (light off) and stop reading; resume reopens it. */
  private async setPaused(pause: boolean): Promise<void> {
    if (pause === this.paused) return;
    this.paused = pause;
    if (pause) {
      this.stopPump?.();
      this.stopPump = null;
      stopCamera(this.video, this.stream);
      this.stream = null;
    } else {
      try {
        await this.openCamera();
      } catch (e) {
        this.emit({ type: 'error', error: e instanceof CameraError ? e.message : String(e), code: e instanceof CameraError ? e.code : 'camera' });
      }
    }
  }

  close(): void {
    if (this.closed) return;
    this.stopPump?.();
    stopCamera(this.video, this.stream);
    this.recog.postMessage({ type: 'stop' });
    this.recog.terminate();
    this.graphs.forEach((g) => g.worker.terminate());
    this.readyState = CLOSED;
    this.closed = true;
    this.onclose?.({});
  }
}

function rgbToDataUrl(w: number, h: number, rgb: Uint8Array): string {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    img.data[j] = rgb[i]!; img.data[j + 1] = rgb[i + 1]!; img.data[j + 2] = rgb[i + 2]!; img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}

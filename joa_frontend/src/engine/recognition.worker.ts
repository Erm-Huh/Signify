/**
 * Recognition worker: both ONNX models (onnxruntime-web, WASM by default, WebGPU opt-in with
 * fallback), the RecognitionEngine (word + letter + router + text buffer) and the 20 Hz
 * loop that publishes ws_bridge-compatible `state` messages to the page.
 */
import { ASSETS, LETTERS_ENABLED, assetUrl, type ExecutionProvider } from './config';
import { SignRecognizer, type ModelMeta } from './word/model';
import { wordLogitsFn } from './word/ort-session';
import { AlphabetModel, alphabetLogitsFn } from './alphabet/model';
import { RecognitionEngine, STATE_HZ } from './session/engine';
import { RateMeter, heapMb, summary } from './metrics';
import { nowS } from './config';

type Ort = typeof import('onnxruntime-web');
interface InitMsg { type: 'init'; ep: ExecutionProvider; letters: boolean; holisticPort: MessagePort; handPort: MessagePort | null }

let engine: RecognitionEngine | null = null;
let loop: ReturnType<typeof setInterval> | null = null;
const load: Record<string, number> = {};
const rates = { holistic: new RateMeter(), hand: new RateMeter() };
const graphMs = { holistic: [] as number[], hand: [] as number[] };
let epUsed: ExecutionProvider = 'wasm';
let epNote = '';
const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

async function loadOrt(ep: ExecutionProvider): Promise<{ ort: Ort; ep: ExecutionProvider }> {
  if (ep === 'webgpu') {
    try {
      if (!('gpu' in navigator) || !(await (navigator as any).gpu.requestAdapter())) throw new Error('WebGPU is not available in this browser');
      const ort = (await import('onnxruntime-web/webgpu')) as unknown as Ort;
      configure(ort);
      return { ort, ep: 'webgpu' };
    } catch (e) {
      epNote = `WebGPU unavailable, using WebAssembly (${String(e).slice(0, 120)})`;
    }
  }
  const ort = (await import('onnxruntime-web/wasm')) as unknown as Ort;
  configure(ort);
  return { ort, ep: 'wasm' };
}

function configure(ort: Ort) {
  ort.env.wasm.wasmPaths = assetUrl(ASSETS.ortWasm);
  // GitHub Pages cannot send COOP/COEP headers -> no SharedArrayBuffer -> single thread.
  ort.env.wasm.numThreads = (self as any).crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.logLevel = 'error';
}

async function fetchBytes(path: string): Promise<Uint8Array> {
  const r = await fetch(assetUrl(path));
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}
const fetchJson = async <T>(path: string): Promise<T> => JSON.parse(new TextDecoder().decode(await fetchBytes(path))) as T;

async function session(ort: Ort, ep: ExecutionProvider, bytes: Uint8Array) {
  const providers = ep === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
  return ort.InferenceSession.create(bytes, { executionProviders: providers, graphOptimizationLevel: 'all' });
}

async function init(msg: InitMsg) {
  const t0 = performance.now();
  const { ort, ep } = await loadOrt(msg.ep);
  epUsed = ep;
  load['runtime_ms'] = performance.now() - t0;

  const wordTask = (async () => {
    const s = performance.now();
    const [bytes, meta, labels] = await Promise.all([fetchBytes(ASSETS.wordModel), fetchJson<ModelMeta>(ASSETS.wordMeta), fetchJson<any>(ASSETS.wordLabels)]);
    load['word_fetch_ms'] = performance.now() - s;
    const s2 = performance.now();
    const sess = await session(ort, ep, bytes);
    const rec = new SignRecognizer(meta, labels, await wordLogitsFn(ort, sess, meta.featureDim));
    await rec.logits(new Float32Array(rec.minFrames * rec.featureDim), rec.minFrames); // warm-up, as model.py
    load['word_session_ms'] = performance.now() - s2;
    return rec;
  })();
  const letters = msg.letters && LETTERS_ENABLED;
  const alphaTask = letters ? (async () => {
    const s = performance.now();
    const [bytes, names] = await Promise.all([fetchBytes(ASSETS.alphabetModel), fetchBytes(ASSETS.alphabetClasses)]);
    load['letter_fetch_ms'] = performance.now() - s;
    const s2 = performance.now();
    const sess = await session(ort, ep, bytes);
    const m = new AlphabetModel(AlphabetModel.parseClassNames(new TextDecoder().decode(names)), await alphabetLogitsFn(ort, sess));
    await m.logits({ width: 96, height: 96, data: new Uint8Array(96 * 96 * 3) }); // warm-up
    load['letter_session_ms'] = performance.now() - s2;
    return m;
  })() : Promise.resolve(null);

  const [rec, alpha] = await Promise.all([wordTask, alphaTask]);
  engine = new RecognitionEngine(rec, alpha, { source: 'camera' });
  load['total_ms'] = performance.now() - t0;

  msg.holisticPort.onmessage = (ev) => {
    const m = ev.data;
    rates.holistic.tick(m.t);
    push(graphMs.holistic, m.ms);
    engine?.pushFrame(m.t, { holistic: m.landmarks, width: m.width, height: m.height });
  };
  if (msg.handPort) {
    msg.handPort.onmessage = (ev) => {
      const m = ev.data;
      rates.hand.tick(m.t);
      push(graphMs.hand, m.ms);
      engine?.pushFrame(m.t, { handSeen: true, hand: m.px, width: m.width, height: m.height });
    };
  }
  loop = setInterval(tick, 1000 / STATE_HZ);
  post({ type: 'ready', ep: epUsed, epNote, letters: !!alpha, modes: engine.modes, load: round(load) });
}

function push(arr: number[], v: number) {
  arr.push(v);
  if (arr.length > 120) arr.shift();
}
const round = (o: Record<string, number>) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Math.round(v)]));

function tick() {
  if (!engine) return;
  const now = nowS();
  const state = engine.step(now);
  const word = engine.word;
  state['metrics'] = {
    engine: 'browser', ep: epUsed, ep_note: epNote || undefined, load_ms: round(load),
    holistic_fps: rates.holistic.rate(now), hand_fps: rates.hand.rate(now),
    holistic_ms: summary(graphMs.holistic), hand_ms: summary(graphMs.hand),
    word_infer_ms: word ? summary(word.stats.inferMs) : null, word_lag_ms: word ? summary(word.stats.resultLagMs) : null,
    word_windows: word?.stats.windows ?? 0, word_skipped_busy: word?.stats.skippedBusy ?? 0,
    letter_ms: summary(engine.stats.letterMs), hand_dropped: engine.stats.handDropped, heap_mb: heapMb(),
  };
  const transfer: Transferable[] = [];
  const skel = (state['debug'] as any)?.skeleton_rgb;
  if (skel) transfer.push(skel.data.buffer);
  post(state, transfer);
}

self.onmessage = (ev: MessageEvent) => {
  const m = ev.data;
  if (m.type === 'init') init(m).catch((e) => post({ type: 'error', fatal: true, error: `Could not load the sign models: ${String(e)}` }));
  else if (m.type === 'cmd' && engine) {
    if (!engine.command(String(m.cmd))) post({ type: 'warn', error: `unknown command ${JSON.stringify(m.cmd)}` });
  } else if (m.type === 'debug' && engine) engine.debug = !!m.on;
  else if (m.type === 'stop' && loop) { clearInterval(loop); loop = null; }
};

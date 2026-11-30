#!/usr/bin/env node
/**
 * Fills joa_frontend/public/generated/ (git-ignored) with everything the browser engine loads,
 * so the site serves every file itself (no CDN at runtime):
 *
 *   models/            word model (always) and alphabet model (only with VITE_ENABLE_LETTERS=1),
 *                      copied byte-for-byte from water_backend/models (the single source of truth)
 *   mediapipe/         holistic_landmarker.task (always), hand_landmarker.task (letters only),
 *                      downloaded once at a pinned version and checked against SHA-256
 *   mediapipe/wasm/    tasks-vision module wasm, from node_modules
 *   ort/               onnxruntime-web wasm (+ the WebGPU build unless VITE_ENABLE_WEBGPU=0)
 *   MANIFEST.json      what was shipped: path, bytes, sha256, version, licence
 *
 * The letter model's weights are trained partly on a GPL-2.0 dataset (see
 * water_backend/models/alphabet/ATTRIBUTION.md), so public builds leave them out.
 */
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'joa_frontend/public/generated');
const CACHE = join(ROOT, 'node_modules/.cache/signify-assets');
const LETTERS = process.env.VITE_ENABLE_LETTERS === '1';
const WEBGPU = process.env.VITE_ENABLE_WEBGPU !== '0';
const pkg = (name) => JSON.parse(readFileSync(join(ROOT, 'node_modules', name, 'package.json'), 'utf8')).version;

const TASKS = {
  'holistic_landmarker.task': {
    url: 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task',
    sha256: 'e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8',
  },
  'hand_landmarker.task': {
    url: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    sha256: 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1',
  },
};

const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const manifest = [];

function put(dest, buf, meta) {
  const path = join(OUT, dest);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, buf);
  manifest.push({ path: dest, bytes: buf.length, sha256: sha256(buf), ...meta });
}
const copy = (src, dest, meta) => put(dest, readFileSync(join(ROOT, src)), { source: src, ...meta });

async function task(name) {
  const { url, sha256: want } = TASKS[name];
  const cached = join(CACHE, name);
  let buf = existsSync(cached) ? readFileSync(cached) : null;
  if (!buf || sha256(buf) !== want) {
    console.log(`downloading ${name} ...`);
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    buf = Buffer.from(await r.arrayBuffer());
    if (sha256(buf) !== want) throw new Error(`${name}: SHA-256 mismatch (got ${sha256(buf)}); refusing to ship it`);
    mkdirSync(CACHE, { recursive: true });
    writeFileSync(cached, buf);
  }
  put(`mediapipe/${name}`, buf, { source: url, licence: 'Apache-2.0 (MediaPipe)' });
}

rmSync(OUT, { recursive: true, force: true }); // never leave a stale alphabet model behind
mkdirSync(OUT, { recursive: true });

const GS = { licence: 'MIT (GestureSign); data asl-signs CC BY 4.0' };
copy('water_backend/models/model.onnx', 'models/model.onnx', GS);
copy('water_backend/models/model-meta.json', 'models/model-meta.json', GS);
copy('water_backend/models/labels.json', 'models/labels.json', GS);
await task('holistic_landmarker.task');
if (LETTERS) {
  const AL = { licence: 'code MIT; weights trained on GPL-2.0 + CC0 data (unresolved, see ATTRIBUTION.md)' };
  copy('water_backend/models/alphabet/asl_cnn_model.onnx', 'models/alphabet/asl_cnn_model.onnx', AL);
  copy('water_backend/models/alphabet/class_names.txt', 'models/alphabet/class_names.txt', AL);
  await task('hand_landmarker.task');
}

const MP = { version: pkg('@mediapipe/tasks-vision'), licence: 'Apache-2.0' };
for (const f of ['vision_wasm_module_internal.js', 'vision_wasm_module_internal.wasm']) {
  copy(`node_modules/@mediapipe/tasks-vision/wasm/${f}`, `mediapipe/wasm/${f}`, MP);
}
const ORT = { version: pkg('onnxruntime-web'), licence: 'MIT' };
const ortFiles = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];
if (WEBGPU) ortFiles.push('ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm');
for (const f of ortFiles) copy(`node_modules/onnxruntime-web/dist/${f}`, `ort/${f}`, ORT);

if (process.env.VITE_VALIDATE === '1') {
  // Python-vs-browser validation only (validate.html); never part of the public build.
  const { readdirSync } = await import('node:fs');
  const ex = join(ROOT, 'water_backend/examples');
  const clips = { 'hello.mp4': 'hello.mp4', 'thank_you.mp4': 'thank_you.mp4' };
  for (const f of readdirSync(ex)) if (/^Movie .*2\.0[01].*\.mov$/.test(f)) clips[f] = f.includes('2.00') ? 'movie_200pm.mov' : 'movie_201pm.mov';
  for (const [src, dest] of Object.entries(clips)) copy(`water_backend/examples/${src}`, `validation/${dest}`, { licence: 'see water_backend/examples/ATTRIBUTION.md' });
}

writeFileSync(join(OUT, 'MANIFEST.json'), JSON.stringify({ letters: LETTERS, webgpu: WEBGPU, files: manifest }, null, 1));
const mb = manifest.reduce((a, f) => a + f.bytes, 0) / 1048576;
console.log(`prepared ${manifest.length} files (${mb.toFixed(1)} MB) in ${relative(ROOT, OUT)}; letters ${LETTERS ? 'ON' : 'off'}, webgpu ${WEBGPU ? 'on' : 'off'}`);

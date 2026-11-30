#!/usr/bin/env node
/**
 * Post-build guard for the public site (CI runs it before deploying):
 *  - every shipped model file is byte-identical to water_backend/models (single source of truth)
 *  - no alphabet weights unless the build was made with VITE_ENABLE_LETTERS=1
 *  - no validation clips, no source maps of secrets, no API keys in shipped text files
 * Usage: node scripts/check-dist.mjs [--allow-letters]
 */
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(fileURLToPath(new URL('.', import.meta.url)), '..');
const DIST = join(ROOT, 'dist');
const allowLetters = process.argv.includes('--allow-letters');
const fail = [];
const sha = (p) => createHash('sha256').update(readFileSync(p)).digest('hex');
const walk = (d) => readdirSync(d).flatMap((f) => (statSync(join(d, f)).isDirectory() ? walk(join(d, f)) : [join(d, f)]));

if (!existsSync(DIST)) { console.error('dist/ not found: run npm run build first'); process.exit(1); }
const files = walk(DIST);
const gen = join(DIST, 'generated');
for (const [shipped, source] of [['models/model.onnx', 'model.onnx'], ['models/model-meta.json', 'model-meta.json'], ['models/labels.json', 'labels.json'],
  ['models/alphabet/asl_cnn_model.onnx', 'alphabet/asl_cnn_model.onnx'], ['models/alphabet/class_names.txt', 'alphabet/class_names.txt']]) {
  const p = join(gen, shipped);
  if (!existsSync(p)) { if (!shipped.includes('alphabet')) fail.push(`missing ${shipped}`); continue; }
  if (sha(p) !== sha(join(ROOT, 'water_backend/models', source))) fail.push(`${shipped} differs from water_backend/models/${source}`);
}
const alphabet = files.filter((f) => /asl_cnn_model|class_names\.txt|hand_landmarker\.task/.test(f));
if (alphabet.length && !allowLetters) fail.push(`letter model files in a public build: ${alphabet.map((f) => relative(DIST, f)).join(', ')}`);
const clips = files.filter((f) => /generated\/validation\//.test(f) || /validate\.html$/.test(f));
if (clips.length) fail.push(`validation-only files shipped: ${clips.map((f) => relative(DIST, f)).join(', ')}`);
for (const f of files.filter((x) => /\.(js|mjs|html|json|css|md)$/.test(x))) {
  const t = readFileSync(f, 'utf8');
  if (/ELEVENLABS_API_KEY\s*=\s*\S|xi-api-key["']?\s*:\s*["'][A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{20,}|sk_[a-f0-9]{40,}/.test(t)) fail.push(`possible API key in ${relative(DIST, f)}`);
}
// Pages are served from the domain root (usesignify.com): one folder per page, plus redirects from the old URLs.
for (const page of ['index.html', 'translate/index.html', 'how/index.html', 'why/index.html', 'team/index.html',
  'joa_frontend/index.html', 'joa_frontend/visit.html', 'joa_frontend/how.html', 'joa_frontend/why.html', 'joa_frontend/team.html']) {
  if (!existsSync(join(DIST, page))) fail.push(`missing page ${page}`);
}
for (const f of files.filter((x) => /\.(js|mjs|html|css)$/.test(x))) {
  if (readFileSync(f, 'utf8').includes('/Signify/joa_frontend')) fail.push(`old /Signify/joa_frontend path in ${relative(DIST, f)}`);
}
const mb = files.reduce((a, f) => a + statSync(f).size, 0) / 1048576;
if (fail.length) { console.error('check-dist FAILED:\n - ' + fail.join('\n - ')); process.exit(1); }
console.log(`check-dist ok: ${files.length} files, ${mb.toFixed(1)} MB, letters ${alphabet.length ? 'included' : 'excluded'}`);

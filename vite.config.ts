import { defaultClientConditions, defineConfig, type Plugin } from 'vite';
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, 'joa_frontend');
const { SIGNIFY_HTTPS_CERT: cert, SIGNIFY_HTTPS_KEY: key } = process.env;
const https = cert && key ? { cert: readFileSync(cert), key: readFileSync(key) } : undefined;
// The site is served from the root of https://usesignify.com/ with one folder per page.
// validate.html (Python-vs-browser landmark comparison) is only built for the validation run.
const pages: Record<string, string> = {
  index: 'index.html',
  translate: 'translate/index.html',
  how: 'how/index.html',
  why: 'why/index.html',
  team: 'team/index.html',
  ...(process.env.VITE_VALIDATE === '1' ? { validate: 'validate.html' } : {}),
};
/** Old URLs (…/Signify/joa_frontend/*.html, which GitHub redirects to usesignify.com/joa_frontend/*.html). */
export const LEGACY_REDIRECTS: Record<string, string> = {
  'joa_frontend/index.html': '/',
  'joa_frontend/visit.html': '/translate/',
  'joa_frontend/how.html': '/how/',
  'joa_frontend/why.html': '/why/',
  'joa_frontend/team.html': '/team/',
};
const redirectPage = (to: string) => `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Signify</title>
<meta name="robots" content="noindex"><link rel="canonical" href="${to}">
<script>location.replace(${JSON.stringify(to)} + location.search + location.hash)</script>
<meta http-equiv="refresh" content="0; url=${to}">
</head><body><p>This page has moved to <a href="${to}">${to}</a>.</p></body></html>
`;

/** The pages' classic scripts and media (assets/view.js, photos, demo video) are copied as-is, not bundled. */
function copyClassicAssets(): Plugin {
  let outDir = '';
  return {
    name: 'signify-copy-classic-assets',
    apply: 'build',
    configResolved(c) { outDir = c.build.outDir; },
    closeBundle() {
      cpSync(resolve(root, 'assets'), resolve(outDir, 'assets'), { recursive: true });
      for (const f of ['README.md']) if (existsSync(resolve(root, f))) cpSync(resolve(root, f), resolve(outDir, f));
      for (const [from, to] of Object.entries(LEGACY_REDIRECTS)) {
        mkdirSync(resolve(outDir, from, '..'), { recursive: true });
        writeFileSync(resolve(outDir, from), redirectPage(to));
      }
    },
  };
}

export default defineConfig({
  root,
  base: '/',
  publicDir: resolve(root, 'public'),
  plugins: [copyClassicAssets()],
  build: {
    outDir: resolve(import.meta.dirname, 'dist'),
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: { input: Object.fromEntries(Object.entries(pages).map(([k, f]) => [k, resolve(root, f)])) },
  },
  // onnxruntime-web's "extern wasm" builds: the .wasm files come from generated/ort/ (ort.env.wasm.wasmPaths)
  // instead of Vite emitting a second, unused copy of each (~43 MB).
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions] },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web', '@mediapipe/tasks-vision'] },
  server: { port: 5173, strictPort: false, https },
  // Phones only allow the camera over HTTPS: SIGNIFY_HTTPS_CERT/KEY (e.g. from mkcert) + `--host` for LAN testing.
  preview: { port: 4173, https },
});

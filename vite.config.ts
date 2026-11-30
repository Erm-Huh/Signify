import { defaultClientConditions, defineConfig, type Plugin } from 'vite';
import { cpSync, existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, 'joa_frontend');
const { SIGNIFY_HTTPS_CERT: cert, SIGNIFY_HTTPS_KEY: key } = process.env;
const https = cert && key ? { cert: readFileSync(cert), key: readFileSync(key) } : undefined;
// validate.html (Python-vs-browser landmark comparison) is only built for the validation run.
const pages = ['index', 'visit', 'how', 'why', 'team', ...(process.env.VITE_VALIDATE === '1' ? ['validate'] : [])];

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
    },
  };
}

export default defineConfig({
  root,
  base: '/Signify/joa_frontend/',
  publicDir: resolve(root, 'public'),
  plugins: [copyClassicAssets()],
  build: {
    outDir: resolve(import.meta.dirname, 'dist/joa_frontend'),
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: { input: Object.fromEntries(pages.map((p) => [p, resolve(root, `${p}.html`)])) },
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

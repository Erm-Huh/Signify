import { defineConfig } from '@playwright/test';
import { resolve } from 'node:path';

// Fake cameras made from water_backend/examples by tests/e2e/make-fake-cameras.sh (y4m, 640 px, 30 fps).
const cam = (name: string) => resolve(import.meta.dirname, `node_modules/.cache/signify-e2e/${name}.y4m`);
const chromeCam = (name: string) => ({
  launchOptions: {
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${cam(name)}`, '--enable-unsafe-webgpu'],
  },
  permissions: ['camera'],
});

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 180_000,
  expect: { timeout: 120_000 },
  workers: 1,
  reporter: [['list']],
  use: { baseURL: 'http://localhost:4173/Signify/joa_frontend/', trace: 'retain-on-failure' },
  webServer: { command: 'npx vite preview --port 4173 --strictPort', url: 'http://localhost:4173/Signify/joa_frontend/visit.html', reuseExistingServer: true },
  projects: [
    { name: 'chromium-hello', use: { browserName: 'chromium', ...chromeCam('hello') }, grep: /@hello/ },
    { name: 'chromium-movie', use: { browserName: 'chromium', ...chromeCam('movie') }, grep: /@movie/ },
    { name: 'webkit', use: { browserName: 'webkit', permissions: ['camera'] }, grep: /@webkit/ },
  ],
});

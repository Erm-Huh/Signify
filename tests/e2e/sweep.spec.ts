import { test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';
import { REFERENCE, expand, readJson } from '../unit/helpers';
import { loadWordRecognizer } from '../unit/ort';
import { DEFAULT_LIVE_CONFIG, LiveRecognizer } from '../../joa_frontend/src/engine/word/live';
import * as lm from '../../joa_frontend/src/engine/word/landmarks';

// Sweep Holistic's minHandLandmarksConfidence: hand-presence agreement with Python + emitted words.
const CLIPS = [['hello', 'hello.mp4', 1 / 30], ['thank_you', 'thank_you.mp4', 1 / 120], ['movie_200pm', 'movie_200pm.mov', 1 / 30], ['movie_201pm', 'movie_201pm.mov', 1 / 30]] as const;
const VALUES = (process.env.SWEEP ?? '0.5,0.7,0.85').split(',').map(Number);

test('@hello @sweep holistic hand confidence', async ({ page }) => {
  test.skip(!process.env.SWEEP_RUN, 'set SWEEP_RUN=1');
  test.setTimeout(60 * 60_000);
  await page.goto('validate.html');
  await page.waitForFunction(() => (window as any).signifyValidate);
  const rec = await loadWordRecognizer();
  const rows: any[] = [];
  for (const v of VALUES) {
    for (const [name, file, dt] of CLIPS) {
      const py = readJson(REFERENCE + `word_live_${name}.json`);
      const hol = await page.evaluate((o) => (window as any).signifyValidate(o), { clip: file, times: py.times, kind: 'holistic', delegate: 'CPU', frameDt: dt, minHandConfidence: v });
      const T = py.times.length;
      const pyF = expand(py.points, py.frames);
      const br = new Float32Array(T * lm.FRAME_SIZE);
      hol.frames.forEach((f: (number | null)[], t: number) => f.forEach((x, i) => { br[t * lm.FRAME_SIZE + i] = x == null ? NaN : x; }));
      const agree = (start: number) => {
        let a = 0, onlyB = 0, onlyP = 0;
        for (let t = 0; t < T; t++) {
          const p = Number.isFinite(pyF.data[lm.at(t, start, 0)]!), b = Number.isFinite(br[lm.at(t, start, 0)]!);
          if (p === b) a++; else if (b) onlyB++; else onlyP++;
        }
        return { agreement: +(a / T).toFixed(3), only_browser: onlyB, only_python: onlyP };
      };
      const live = new LiveRecognizer(rec, DEFAULT_LIVE_CONFIG, () => 0);
      for (let k = 0; k < T; k++) { live.push(py.times[k], br.slice(k * lm.FRAME_SIZE, (k + 1) * lm.FRAME_SIZE)); const j = live.tick(py.times[k]); if (j) await j; }
      const row = { minHandConfidence: v, clip: name, left: agree(lm.LEFT_HAND_START), right: agree(lm.RIGHT_HAND_START), emitted: live.decision.emitted, python: py.windows.at(-1).emitted };
      rows.push(row);
      console.log(JSON.stringify(row));
    }
  }
  mkdirSync('docs/validation', { recursive: true });
  writeFileSync('docs/validation/sweep.json', JSON.stringify(rows, null, 1));
});

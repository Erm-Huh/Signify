import { beforeAll, describe, expect, it } from 'vitest';
import { existsSync, readdirSync } from 'node:fs';
import { DATA, REFERENCE, expand, maxAbsDiff, readJson } from './helpers';
import { loadWordRecognizer } from './ort';
import { sequenceFeatures } from '../../joa_frontend/src/engine/word/features';
import { fitLength, resample } from '../../joa_frontend/src/engine/word/resample';
import { FRAME_SIZE } from '../../joa_frontend/src/engine/word/landmarks';
import { DEFAULT_LIVE_CONFIG, LiveRecognizer } from '../../joa_frontend/src/engine/word/live';
import type { SignRecognizer } from '../../joa_frontend/src/engine/word/model';

// Goldens from water_backend/scripts/export_reference_fixtures.py (Python + onnxruntime CPU).
const heldout = readJson(DATA + 'heldout_clips.json');
const golden = readJson(REFERENCE + 'word_heldout.json');
const liveFiles = readdirSync(REFERENCE).filter((f) => f.startsWith('word_live_'));

let rec: SignRecognizer;
beforeAll(async () => { rec = await loadWordRecognizer(); });

describe('word model: browser runtime == Python reference', () => {
  it('held-out clips: logits within 1e-4 and identical top-3', async () => {
    for (const [i, clip] of heldout.clips.entries()) {
      const g = golden.clips[i];
      const frames = expand(heldout.points, clip.frames);
      const seq = fitLength(resample({ T: frames.T, D: FRAME_SIZE, data: frames.data }, clip.fps, rec.fps), rec.maxFrames);
      const feats = sequenceFeatures({ T: seq.T, data: seq.data }, rec.featureSet);
      expect(seq.T).toBe(g.T);
      const logits = await rec.logits(feats, seq.T);
      expect(maxAbsDiff(logits, g.logits)).toBeLessThan(1e-4);
      const top = rec.topK(rec.probabilities(logits), 3);
      expect(top.map((x) => x.label)).toEqual(g.top3.map((x: [string, number]) => x[0]));
      top.forEach((x, k) => expect(Math.abs(x.confidence - g.top3[k][1])).toBeLessThan(1e-5));
    }
  });

  it('has live reference traces', () => expect(liveFiles.length).toBeGreaterThan(0));

  for (const file of liveFiles) {
    it(`sliding-window replay of ${file} reproduces every window decision`, async () => {
      const ref = readJson(REFERENCE + file);
      const live = new LiveRecognizer(rec, { ...DEFAULT_LIVE_CONFIG, windowS: ref.config.window_s, intervalS: ref.config.interval_s }, () => 0);
      const frames = expand(ref.points, ref.frames);
      const got: any[] = [];
      for (let k = 0; k < frames.T; k++) {
        const t = ref.times[k];
        live.push(t, frames.data.slice(k * FRAME_SIZE, (k + 1) * FRAME_SIZE));
        const staleBefore = live.stats.staleWindows;
        const job = live.tick(t);
        if (job === false) continue;
        await job;
        if (live.stats.staleWindows > staleBefore) { got.push({ t, stale: true }); continue; }
        got.push({ t, stale: false, d: live.decision, r: live.lastResult });
      }
      expect(got.length).toBe(ref.windows.length);
      ref.windows.forEach((w: any, i: number) => {
        const g = got[i];
        expect(g.stale, `window ${i}`).toBe(w.stale);
        if (w.stale) return;
        const d = g.d;
        expect(d.tEnd).toBeCloseTo(w.t_end, 9);
        expect(d.state, `window ${i} state`).toBe(w.state);
        expect(d.label).toBe(w.label);
        expect(Math.abs(d.confidence - w.confidence)).toBeLessThan(1e-5);
        expect(d.stable).toBe(w.stable);
        expect(d.justEmitted).toBe(w.just_emitted);
        expect(d.emitted).toEqual(w.emitted);
        expect(g.r.reason).toBe(w.reason);
        expect(g.r.partialView).toBe(w.partial);
        if (w.probs_top3 === null) expect(g.r.probs).toBeNull();
        else {
          const top = rec.topK(g.r.probs, 3);
          expect(top.map((x) => x.label), `window ${i} top-3`).toEqual(w.probs_top3.map((x: any) => x[0]));
          top.forEach((x, k) => expect(Math.abs(x.confidence - w.probs_top3[k][1])).toBeLessThan(1e-5));
        }
      });
      console.log(file, 'emitted', got.filter((g) => !g.stale).at(-1)?.d.emitted);
    });
  }
});

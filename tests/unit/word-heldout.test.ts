import { beforeAll, describe, expect, it } from 'vitest';
import { DATA, expand, readJson } from './helpers';
import { loadWordRecognizer } from './ort';
import { sequenceFeatures } from '../../joa_frontend/src/engine/word/features';
import { fitLength, resample } from '../../joa_frontend/src/engine/word/resample';
import { FRAME_SIZE } from '../../joa_frontend/src/engine/word/landmarks';
import type { SignRecognizer } from '../../joa_frontend/src/engine/word/model';

// Six real asl-signs clips from held-out signers (water_backend/tests/test_pipeline.py::test_heldout_clips).
const replay = readJson(DATA + 'heldout_clips.json');

describe('word model on held-out clips (ORT Web, WASM)', () => {
  let rec: SignRecognizer;
  beforeAll(async () => { rec = await loadWordRecognizer(); });

  it('ranks the true sign in the top 3 for >= 5 of 6 clips, like the Python test', async () => {
    let top1 = 0, top3 = 0;
    for (const clip of replay.clips) {
      const frames = expand(replay.points, clip.frames);
      const seq = fitLength(resample({ T: frames.T, D: FRAME_SIZE, data: frames.data }, clip.fps, rec.fps), rec.maxFrames);
      const feats = sequenceFeatures({ T: seq.T, data: seq.data }, rec.featureSet);
      const pred = await rec.predict(feats, seq.T, 3);
      const signs = pred.top.map((g) => g.sign);
      console.log(clip.sign.padStart(8), '->', pred.top.map((g) => `${g.label} ${g.confidence.toFixed(4)}`).join(', '));
      top1 += Number(signs[0] === clip.sign);
      top3 += Number(signs.includes(clip.sign));
    }
    console.log(`top-1 ${top1}/6, top-3 ${top3}/6`);
    expect(top3).toBeGreaterThanOrEqual(5);
  });
});

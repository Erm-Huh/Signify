import { describe, expect, it } from 'vitest';
import { DATA, expand, maxAbsDiff, readJson } from './helpers';
import { frameFeatures, sequenceFeatures, type FeatureSet } from '../../joa_frontend/src/engine/word/features';
import { fitLength, resample } from '../../joa_frontend/src/engine/word/resample';
import { FRAME_SIZE } from '../../joa_frontend/src/engine/word/landmarks';

// Upstream train/serve parity fixture (GestureSign shared/fixtures/features.json),
// the same file water_backend/tests/test_pipeline.py checks the Python against.
const fixture = readJson(DATA + 'feature_fixtures.json');

describe('GestureSign features match the upstream parity fixture', () => {
  for (const c of fixture.cases) {
    it(`${c.name} (${c.kind})`, () => {
      const frames = expand(fixture.points, c.frames);
      const expected: number[] = c.expected.features.flat();
      let got: Float32Array;
      if (c.kind === 'sequence') {
        const seq = fitLength(resample({ T: frames.T, D: FRAME_SIZE, data: frames.data }, c.srcFps, c.fps), c.maxFrames);
        got = sequenceFeatures({ T: seq.T, data: seq.data }, c.featureSet as FeatureSet);
        expect(seq.T).toBe(c.expected.length);
      } else {
        got = frameFeatures(frames.data.subarray(0, FRAME_SIZE), c.featureSet as FeatureSet);
      }
      expect(got.length).toBe(expected.length);
      expect(maxAbsDiff(got, expected)).toBeLessThanOrEqual(fixture.tolerance);
    });
  }
});

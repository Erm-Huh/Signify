import { describe, expect, it } from 'vitest';
import { REFERENCE, DATA, readJson } from './helpers';
import { normalizeLandmarks, renderSkeleton } from '../../joa_frontend/src/engine/alphabet/preprocessing';

// Goldens: water_backend/scripts/export_reference_fixtures.py (cv2 4.11 + numpy 1.26).
const golden = readJson(REFERENCE + 'alphabet_skeletons.json');
const ref = readJson(DATA + 'alphabet_reference_landmarks.json');

function diffStats(a: Uint8Array, b: Uint8Array) {
  let n = 0, max = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (d) { n++; max = Math.max(max, d); }
  }
  return { n, max };
}

describe('skeleton renderer is pixel-identical to cv2', () => {
  it('normalize_landmarks matches the Python float32 output exactly', () => {
    for (const c of golden.cases.filter((c: any) => c.points_px)) {
      const got = normalizeLandmarks(Float32Array.from(c.points_px.flat()));
      expect(Array.from(got)).toEqual(Array.from(Float32Array.from(c.norm.flat())));
    }
    expect(Object.keys(ref).length).toBe(23);
  });

  it(`renders all ${golden.cases.length} reference + augmented skeletons byte-for-byte`, () => {
    const bad: string[] = [];
    for (const c of golden.cases) {
      const want = Uint8Array.from(Buffer.from(c.skeleton_b64, 'base64'));
      const got = renderSkeleton(Float32Array.from(c.norm.flat()), golden.size).data;
      const s = diffStats(got, want);
      if (s.n) bad.push(`${c.name}: ${s.n} bytes differ (max ${s.max})`);
    }
    expect(bad).toEqual([]);
  });
});

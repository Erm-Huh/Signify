import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { N_POINTS, FRAME_SIZE, type Frames } from '../../joa_frontend/src/engine/word/landmarks';

export const ROOT = fileURLToPath(new URL('../../', import.meta.url));
export const DATA = ROOT + 'water_backend/tests/data/';
export const REFERENCE = DATA + 'reference/';

export const readJson = <T = any>(path: string): T => JSON.parse(readFileSync(path, 'utf8')) as T;

/** Upstream JSON (x, y of selected points per frame, null = missing) -> [T, 543, 3] with NaN. */
export function expand(points: number[], flat: (number | null)[][]): Frames {
  const T = flat.length;
  const data = new Float32Array(T * FRAME_SIZE).fill(NaN);
  for (let t = 0; t < T; t++) {
    const row = flat[t]!;
    points.forEach((p, i) => {
      const x = row[2 * i], y = row[2 * i + 1];
      data[(t * N_POINTS + p) * 3] = x == null ? NaN : x;
      data[(t * N_POINTS + p) * 3 + 1] = y == null ? NaN : y;
    });
  }
  return { T, data };
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error(`length ${a.length} != ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
}

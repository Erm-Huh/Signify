import { beforeAll, describe, expect, it } from 'vitest';
import { readdirSync } from 'node:fs';
import { DATA, REFERENCE, maxAbsDiff, readJson } from './helpers';
import { loadAlphabetModel } from './ort';
import { normalizeLandmarks, renderSkeleton } from '../../joa_frontend/src/engine/alphabet/preprocessing';
import { AlphabetModel, AlphabetStream } from '../../joa_frontend/src/engine/alphabet/model';
import { COMMIT_FRAMES } from '../../joa_frontend/src/engine/alphabet/spelling';

const ref = readJson(DATA + 'alphabet_reference_landmarks.json');
const skeletons = readJson(REFERENCE + 'alphabet_skeletons.json');
const liveFiles = readdirSync(REFERENCE).filter((f) => f.startsWith('alphabet_live_'));
const pts = (letter: string) => Float32Array.from(ref[letter].points_px.flat());

let model: AlphabetModel;
beforeAll(async () => { model = await loadAlphabetModel(); });

describe('alphabet model: browser runtime == Python reference', () => {
  it('reproduces upstream logits on the 23 reference hands (atol 2e-3, 21/23 top-1)', async () => {
    let hits = 0, worst = 0;
    for (const [letter, row] of Object.entries<any>(ref)) {
      const logits = await model.logits(renderSkeleton(normalizeLandmarks(pts(letter))));
      worst = Math.max(worst, maxAbsDiff(logits, row.logits));
      let arg = 0;
      logits.forEach((v, i) => { if (v > logits[arg]!) arg = i; });
      hits += Number(model.classNames[arg] === letter);
    }
    console.log('max |logit - upstream|', worst);
    expect(worst).toBeLessThan(2e-3);
    expect(hits).toBe(21);
  });

  it('ORT Web logits match Python onnxruntime on the same 92 images (< 1e-4)', async () => {
    let worst = 0;
    for (const c of skeletons.cases) {
      const img = { width: 96, height: 96, data: Uint8Array.from(Buffer.from(c.skeleton_b64, 'base64')) };
      worst = Math.max(worst, maxAbsDiff(await model.logits(img), c.logits));
    }
    console.log('max |ORT Web - ORT CPU| logits', worst);
    expect(worst).toBeLessThan(1e-4);
  });

  for (const file of liveFiles) {
    it(`replays ${file}: every per-frame decision matches`, async () => {
      const live = readJson(REFERENCE + file);
      const stream = new AlphabetStream(model, () => 0);
      const mismatches: string[] = [];
      let worstConf = 0;
      for (const [i, fr] of live.frames.entries()) {
        const want = live.trace[i];
        const r = await stream.update(fr.points_px ? Float32Array.from(fr.points_px.flat()) : null, fr.t);
        worstConf = Math.max(worstConf, Math.abs(r.confidence - want.confidence));
        const got = { hand: r.handDetected, best: r.best, static_best: r.staticBest, motion_override: r.motionOverride, moving: r.moving,
          passes: r.passesThreshold, stable: r.stable, committed: r.committed, top: r.top.map((g) => g.label) };
        const exp = { hand: want.hand, best: want.best, static_best: want.static_best, motion_override: want.motion_override, moving: want.moving,
          passes: want.passes, stable: want.stable, committed: want.committed, top: want.top.map((g: any) => g[0]) };
        if (JSON.stringify(got) !== JSON.stringify(exp) || Math.abs(r.progress - want.progress) > 1e-12) {
          mismatches.push(`frame ${i}: ${JSON.stringify(got)} != ${JSON.stringify(exp)}`);
        }
      }
      console.log(file, 'frames', live.frames.length, 'max |confidence diff|', worstConf, 'commits', live.trace.filter((x: any) => x.committed).map((x: any) => x.committed));
      expect(mismatches).toEqual([]);
      expect(worstConf).toBeLessThan(1e-4);
    });
  }
});

// Ports of water_backend/tests/test_alphabet.py temporal tests.
describe('alphabet temporal rules (ported from test_alphabet.py)', () => {
  it('top-3 sorted and uppercase', async () => {
    const r = await new AlphabetStream(model).update(pts('w'), 0);
    const c = r.top.map((g) => g.confidence);
    expect(r.top.length).toBe(3);
    expect(c).toEqual([...c].sort((a, b) => b - a));
    expect(r.top.every((g) => /^[A-Z]$/.test(g.label))).toBe(true);
    expect(r.best).toBe(r.top[0]!.label);
  });

  it('missing hand resets state', async () => {
    const s = new AlphabetStream(model);
    for (let i = 0; i < 5; i++) await s.update(pts('b'), i / 30);
    const r = await s.update(null, 0.2);
    expect(r.handDetected).toBe(false);
    expect(s.scoreHistory.length).toBe(0);
    expect(s.tracker.buffer.length).toBe(0);
    expect(s.spelling.streak).toBe(0);
  });

  it('low confidence is not committed', async () => {
    const s = new AlphabetStream(model);
    const rs = [];
    for (let i = 0; i < 20; i++) rs.push(await s.update(pts('w'), i / 30));
    expect(rs.every((r) => !r.passesThreshold && r.committed === null)).toBe(true);
    expect(rs.at(-1)!.uncertain).toBe(true);
    expect(rs.at(-1)!.stable).toBe(false);
  });

  it('stability commit and no repeats', async () => {
    const s = new AlphabetStream(model);
    const commits: [number, string][] = [];
    let stableAt: number | null = null;
    for (let i = 0; i < 30; i++) {
      const r = await s.update(pts('b'), i / 30);
      if (r.committed) commits.push([i, r.committed]);
      if (r.stable && stableAt === null) stableAt = i;
    }
    expect(commits).toEqual([[COMMIT_FRAMES - 1, 'B']]);
    expect(stableAt).toBe(COMMIT_FRAMES - 1);
    await s.update(null, 1.1);
    const later = [];
    for (let i = 0; i < 12; i++) later.push((await s.update(pts('b'), 1.2 + i / 30)).committed);
    expect(later.filter((c) => c === 'B').length).toBe(1);
    await s.update(pts('a'), 2.0);
    expect((await s.update(pts('b'), 2.05)).committed).toBeNull();
    const seq = [];
    for (let i = 0; i < 20; i++) seq.push((await s.update(pts('a'), 2.1 + i / 30)).committed);
    for (let i = 0; i < 20; i++) seq.push((await s.update(pts('b'), 2.8 + i / 30)).committed);
    expect(seq.filter(Boolean)).toEqual(['A', 'B']);
  });

  const traj = (base: Float32Array, offsets: [number, number][], hand: number) =>
    offsets.map(([ox, oy]) => base.map((v, k) => (k % 2 ? v + oy * hand : v + ox * hand)));
  const handSize = (p: Float32Array) => {
    const xs = p.filter((_, k) => k % 2 === 0), ys = p.filter((_, k) => k % 2 === 1);
    return Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  };
  const lin = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

  it('J motion overrides static I', async () => {
    const base = pts('i');
    const still = new AlphabetStream(model);
    let r;
    for (let i = 0; i < 30; i++) r = await still.update(base, i / 30);
    expect([r!.staticBest, r!.best, r!.motionOverride]).toEqual(['I', 'I', null]);
    const down = lin(0, 0.9, 25).map((y) => [0, y] as [number, number]);
    const hook = lin(0, -0.6, 15).map((x, i) => [x, lin(0.9, 0.7, 15)[i]!] as [number, number]);
    const hold = Array.from({ length: 6 }, () => [-0.6, 0.7] as [number, number]);
    const moving = new AlphabetStream(model);
    const rs = [];
    for (const [i, p] of traj(base, [...down, ...hook, ...hold], handSize(base)).entries()) rs.push(await moving.update(p, i / 30));
    expect(rs.some((x) => x.best === 'J' && x.motionOverride === 'J' && x.staticBest === 'I')).toBe(true);
  });

  it('Z motion overrides static D', async () => {
    const base = pts('d');
    const a = lin(0, 0.8, 14).map((x) => [x, 0] as [number, number]);
    const b = lin(0.8, 0, 14).map((x, i) => [x, lin(0, 0.6, 14)[i]!] as [number, number]);
    const c = lin(0, 0.8, 14).map((x) => [x, 0.6] as [number, number]);
    const hold = Array.from({ length: 6 }, () => [0.8, 0.6] as [number, number]);
    const s = new AlphabetStream(model);
    const rs = [];
    for (const [i, p] of traj(base, [...a, ...b, ...c, ...hold], handSize(base)).entries()) rs.push(await s.update(p, i / 30));
    expect(rs.some((x) => x.best === 'Z' && x.motionOverride === 'Z')).toBe(true);
    expect(rs.every((x) => x.staticBest === 'D')).toBe(true);
  });
});

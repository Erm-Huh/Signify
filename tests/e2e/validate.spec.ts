import { expect, test } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';
import { REFERENCE, expand, readJson } from '../unit/helpers';
import { loadAlphabetModel, loadWordRecognizer } from '../unit/ort';
import { DEFAULT_LIVE_CONFIG, LiveRecognizer } from '../../joa_frontend/src/engine/word/live';
import { AlphabetStream } from '../../joa_frontend/src/engine/alphabet/model';
import * as lm from '../../joa_frontend/src/engine/word/landmarks';

/**
 * Browser MediaPipe (tasks-vision, in the vision worker) vs Python MediaPipe 0.10.21 (legacy
 * Holistic + Hands) on the SAME decoded frames of each example clip, then both landmark
 * streams through the SAME recogniser. Run: VITE_VALIDATE=1 build, then
 *   npx playwright test --project=chromium-hello tests/e2e/validate.spec.ts
 * Report: docs/validation/summary.json (numbers quoted in docs/BROWSER_MIGRATION.md).
 */
const CLIPS = [
  { name: 'hello', file: 'hello.mp4', dt: 1 / 30 },
  { name: 'thank_you', file: 'thank_you.mp4', dt: 1 / 120 },
  { name: 'movie_200pm', file: 'movie_200pm.mov', dt: 1 / 30 },
  { name: 'movie_201pm', file: 'movie_201pm.mov', dt: 1 / 30 },
];
const PARTS = {
  left_hand: [lm.LEFT_HAND_START, lm.N_HAND], right_hand: [lm.RIGHT_HAND_START, lm.N_HAND],
  pose_upper: null, lips: null,
} as const;
const POSE_UPPER = lm.POSE_UPPER.map((i) => lm.pose(i));

function partIdx(name: keyof typeof PARTS, swap = false): number[] {
  if (name === 'pose_upper') return POSE_UPPER;
  if (name === 'lips') return [...lm.LIPS];
  const start = (name === 'left_hand') !== swap ? lm.LEFT_HAND_START : lm.RIGHT_HAND_START;
  return Array.from({ length: lm.N_HAND }, (_, i) => start + i);
}

function compareHolistic(py: Float32Array, br: Float32Array, T: number, swap = false) {
  const out: Record<string, any> = {};
  for (const name of Object.keys(PARTS) as (keyof typeof PARTS)[]) {
    const pi = partIdx(name), bi = partIdx(name, swap);
    let both = 0, onlyPy = 0, onlyBr = 0, none = 0, err = 0, n = 0;
    const errs: number[] = [];
    for (let t = 0; t < T; t++) {
      const pp = Number.isFinite(py[lm.at(t, pi[0]!, 0)]!), bp = Number.isFinite(br[lm.at(t, bi[0]!, 0)]!);
      if (pp && bp) {
        both++;
        let e = 0;
        pi.forEach((p, k) => { e += Math.hypot(py[lm.at(t, p, 0)]! - br[lm.at(t, bi[k]!, 0)]!, py[lm.at(t, p, 1)]! - br[lm.at(t, bi[k]!, 1)]!); });
        errs.push(e / pi.length); err += e / pi.length; n++;
      } else if (pp) onlyPy++; else if (bp) onlyBr++; else none++;
    }
    errs.sort((a, b) => a - b);
    out[name] = { both, only_python: onlyPy, only_browser: onlyBr, neither: none, agreement: (both + none) / T,
      mean_err: n ? err / n : null, median_err: n ? errs[n >> 1] : null };
  }
  return out;
}

async function emitted(frames: lm.Frames, times: number[], cfg = DEFAULT_LIVE_CONFIG) {
  const rec = await loadWordRecognizer();
  const live = new LiveRecognizer(rec, cfg, () => 0);
  const windows: any[] = [];
  for (let k = 0; k < frames.T; k++) {
    live.push(times[k]!, frames.data.slice(k * lm.FRAME_SIZE, (k + 1) * lm.FRAME_SIZE));
    const job = live.tick(times[k]!);
    if (job === false) continue;
    await job;
    const d = live.decision;
    windows.push({ t: times[k], state: d.state, label: d.label, conf: +d.confidence.toFixed(3), top1: live.lastResult?.probs ? rec.topK(live.lastResult.probs, 1)[0]!.label : null });
  }
  return { emitted: live.decision.emitted, windows };
}

test('@hello @validate browser MediaPipe vs Python MediaPipe on identical frames', async ({ page }) => {
  test.setTimeout(30 * 60_000);
  const probe = await page.request.get('validate.html');
  test.skip(!(probe.ok() && (await probe.text()).includes('<title>Signify validation</title>')), 'needs a VITE_VALIDATE=1 build');
  await page.goto('validate.html');
  await page.waitForFunction(() => (window as any).signifyValidate);
  const summary: any = {};
  mkdirSync('docs/validation', { recursive: true });
  for (const clip of CLIPS) {
    const pyW = readJson(REFERENCE + `word_live_${clip.name}.json`);
    const pyA = readJson(REFERENCE + `alphabet_live_${clip.name}.json`);
    const hol = await page.evaluate((o) => (window as any).signifyValidate(o), { clip: clip.file, times: pyW.times, kind: 'holistic', delegate: 'CPU', frameDt: clip.dt });
    const hand = await page.evaluate((o) => (window as any).signifyValidate(o), { clip: clip.file, times: pyA.frames.map((f: any) => f.t), kind: 'hand', delegate: 'CPU', frameDt: clip.dt });

    const T = pyW.times.length;
    const py = expand(pyW.points, pyW.frames);
    const br = new Float32Array(T * lm.FRAME_SIZE);
    hol.frames.forEach((f: (number | null)[], t: number) => f.forEach((v, i) => { br[t * lm.FRAME_SIZE + i] = v == null ? NaN : v; }));
    const holistic = compareHolistic(py.data, br, T);
    const swapped = compareHolistic(py.data, br, T, true);

    // hands (letter model input): pixel error relative to the hand's size
    let hBoth = 0, hAgree = 0; const hErr: number[] = [];
    pyA.frames.forEach((f: any, i: number) => {
      const b = hand.frames[i];
      const pp = !!f.points_px, bp = !!b;
      if (pp === bp) hAgree++;
      if (pp && bp) {
        hBoth++;
        const P = f.points_px.flat();
        const xs = P.filter((_: number, k: number) => k % 2 === 0), ys = P.filter((_: number, k: number) => k % 2 === 1);
        const size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
        let e = 0;
        for (let k = 0; k < 21; k++) e += Math.hypot(P[2 * k] - b[2 * k], P[2 * k + 1] - b[2 * k + 1]);
        hErr.push(e / 21 / size);
      }
    });
    hErr.sort((a, b) => a - b);

    // the same recogniser on both landmark streams
    const brFrames: lm.Frames = { T, data: br };
    const [wPy, wBr] = [await emitted(py, pyW.times), await emitted(brFrames, pyW.times)];
    const alpha = await loadAlphabetModel();
    const run = async (pts: (Float32Array | null)[]) => {
      const s = new AlphabetStream(alpha, () => 0);
      const commits: string[] = [];
      for (const [i, f] of pyA.frames.entries()) { const r = await s.update(pts[i] ?? null, f.t); if (r.committed) commits.push(r.committed); }
      return commits;
    };
    const lPy = await run(pyA.frames.map((f: any) => (f.points_px ? Float32Array.from(f.points_px.flat()) : null)));
    const lBr = await run(hand.frames.map((f: any) => (f ? Float32Array.from(f) : null)));

    summary[clip.name] = {
      frames: T, browser_renderer: hol.renderer, browser_delegate: hol.delegate,
      holistic, holistic_if_hands_swapped: { left_hand: swapped.left_hand, right_hand: swapped.right_hand },
      hands: { frames: pyA.frames.length, both: hBoth, agreement: hAgree / pyA.frames.length, median_err_hand_widths: hErr[hErr.length >> 1] ?? null, p90_err_hand_widths: hErr[Math.floor(hErr.length * 0.9)] ?? null },
      words: { python_landmarks: wPy.emitted, browser_landmarks: wBr.emitted, python_reference_trace: pyW.windows.at(-1)?.emitted,
        windows: wPy.windows.map((w, i) => ({ t: w.t, python: [w.state, w.label, w.conf, w.top1], browser: [wBr.windows[i]?.state, wBr.windows[i]?.label, wBr.windows[i]?.conf, wBr.windows[i]?.top1] })) },
      letters: { python_landmarks: lPy, browser_landmarks: lBr },
    };
    writeFileSync(`docs/validation/${clip.name}.json`, JSON.stringify({ browser_holistic: hol.frames, browser_hand: hand.frames }));
    console.log(clip.name, JSON.stringify({ hol: Object.fromEntries(Object.entries(holistic).map(([k, v]: any) => [k, [v.agreement.toFixed(2), v.median_err?.toFixed(4)]])),
      hands: [summary[clip.name].hands.agreement.toFixed(2), summary[clip.name].hands.median_err_hand_widths?.toFixed(3)], words: [wPy.emitted, wBr.emitted], letters: [lPy, lBr] }));
  }
  writeFileSync('docs/validation/summary.json', JSON.stringify(summary, null, 1));
  // Sanity: the reference replay itself must reproduce the Python trace.
  for (const c of CLIPS) expect(summary[c.name].words.python_landmarks).toEqual(summary[c.name].words.python_reference_trace);
});

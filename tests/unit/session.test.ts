import { beforeAll, describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { ROOT, REFERENCE, DATA, expand, readJson } from './helpers';
import { loadAlphabetModel, loadWordRecognizer } from './ort';
import { autoCommit, decide, manualOverride, nextMode, DEFAULT_ROUTER_CONFIG, type Mode } from '../../joa_frontend/src/engine/session/router';
import { TextBuffer } from '../../joa_frontend/src/engine/session/text-buffer';
import * as ss from '../../joa_frontend/src/engine/session/smart-spacing';
import { RecognitionEngine } from '../../joa_frontend/src/engine/session/engine';
import type { LiveDecision } from '../../joa_frontend/src/engine/word/live';
import type { AlphabetResult } from '../../joa_frontend/src/engine/alphabet/model';
import { FRAME_SIZE } from '../../joa_frontend/src/engine/word/landmarks';
import type { SignRecognizer } from '../../joa_frontend/src/engine/word/model';
import type { AlphabetModel } from '../../joa_frontend/src/engine/alphabet/model';

// ---------------------------------------------------------------- ports of tests/test_router.py
const NOW = 100.0;
const CFG = { ...DEFAULT_ROUTER_CONFIG, wordMaxAgeS: 1.5, letterMaxAgeS: 0.5 };

function word(state: LiveDecision['state'] = 'sign', { label = 'hello', conf = 0.8, stable = true, age = 0.3, emitted = null as string | null } = {}): LiveDecision {
  return {
    state, label: state === 'sign' ? label : null, confidence: conf, top: [['hello', conf], ['all', 0.05], ['open', 0.01]],
    reason: state === 'sign' ? '' : state === 'not_sure' ? 'low_confidence' : 'no_hands_detected',
    emitted: [], justEmitted: emitted, stable, tEnd: NOW - age, decidedAt: NOW - age + 0.2,
  };
}
function letter({ best = 'A' as string | null, conf = 0.9, stable = true, age = 0.05, hand = true, committed = null as string | null } = {}): AlphabetResult {
  const base = { timestamp: NOW - age, computedAt: NOW - age, inferMs: 0, pointsPx: null, skeleton: null, motionOverride: null, moving: false };
  if (!hand) return { ...base, handDetected: false, top: [], best: null, confidence: 0, staticBest: null, uncertain: true, passesThreshold: false, stable: false, progress: 0, committed: null };
  return {
    ...base, handDetected: true, top: [{ label: best ?? 'A', confidence: conf }, { label: 'S', confidence: 0.05 }, { label: 'T', confidence: 0.02 }],
    best, confidence: conf, staticBest: best, passesThreshold: conf >= 0.75, uncertain: conf <= 0.5, stable, progress: stable ? 1 : 0.5, committed,
  };
}
const NOT_SURE_WORD = word('not_sure', { conf: 0.2, stable: false });
const IDLE_WORD = word('idle', { conf: 0, stable: false });
const WEAK_LETTER = letter({ conf: 0.6, stable: false });

describe('router (test_router.py)', () => {
  const table: [Mode, LiveDecision, AlphabetResult, string, string | null][] = [
    ['AUTO', word(), WEAK_LETTER, 'WORD', 'hello'],
    ['AUTO', NOT_SURE_WORD, letter(), 'LETTER', 'A'],
    ['AUTO', word(), letter(), 'AMBIGUOUS', null],
    ['AUTO', NOT_SURE_WORD, WEAK_LETTER, 'NOT_SURE', null],
    ['AUTO', IDLE_WORD, letter({ hand: false }), 'NO_HANDS', null],
    ['WORD', word(), letter(), 'WORD', 'hello'],
    ['WORD', NOT_SURE_WORD, letter(), 'NOT_SURE', null],
    ['SPELL', word(), letter(), 'LETTER', 'A'],
    ['SPELL', word(), WEAK_LETTER, 'NOT_SURE', null],
    ['SPELL', IDLE_WORD, letter({ hand: false }), 'NO_HANDS', null],
  ];
  it.each(table)('%s routing', (mode, w, l, kind, label) => {
    const d = decide(mode, w, l, NOW, CFG);
    expect([d.kind, d.label]).toEqual([kind, label]);
  });

  it('each model uses only its own threshold', () => {
    let d = decide('AUTO', word('sign', { conf: 0.3 }), letter({ conf: 0.74, stable: false }), NOW, CFG);
    expect([d.kind, d.label]).toEqual(['WORD', 'hello']);
    d = decide('AUTO', NOT_SURE_WORD, letter({ conf: 0.99 }), NOW, CFG);
    expect(d.kind).toBe('LETTER');
  });

  it('ambiguous offers both and never picks', () => {
    for (const [wc, lc] of [[0.95, 0.76], [0.31, 0.99]] as const) {
      const d = decide('AUTO', word('sign', { conf: wc }), letter({ conf: lc }), NOW, CFG);
      expect([d.kind, d.label, d.stable]).toEqual(['AMBIGUOUS', null, false]);
      expect(d.alternatives).toEqual([['WORD', 'hello'], ['LETTER', 'A']]);
      expect(autoCommit(d, 'hello', 'A')).toBeNull();
    }
  });

  it('stale results are ignored and flagged', () => {
    let d = decide('AUTO', word('sign', { age: 2 }), letter({ age: 0.05 }), NOW, CFG);
    expect(d.kind).toBe('LETTER'); expect(d.word.fresh).toBe(false); expect(d.word.note).toBe('stale');
    d = decide('AUTO', word('sign', { age: 0.3 }), letter({ age: 0.8 }), NOW, CFG);
    expect(d.kind).toBe('WORD'); expect(d.letter.fresh).toBe(false); expect(d.letter.note).toBe('stale');
    d = decide('AUTO', word('sign', { age: 3 }), letter({ age: 3 }), NOW, CFG);
    expect(d.kind).toBe('NO_HANDS');
    expect(d.word.ageS).toBeCloseTo(3); expect(d.letter.ageS).toBeCloseTo(3);
  });

  it('unstable results are tentative and not auto-committed', () => {
    const d = decide('WORD', word('sign', { stable: false }), null, NOW, CFG);
    expect([d.kind, d.stable]).toEqual(['WORD', false]);
    expect(autoCommit(d, null, null)).toBeNull();
    expect(decide('WORD', word('sign', { stable: false }), null, NOW, { ...CFG, requireStableForDisplay: true }).kind).toBe('NOT_SURE');
  });

  it('auto-commit rules', () => {
    let d = decide('WORD', word('sign', { emitted: 'hello' }), null, NOW, CFG);
    expect(autoCommit(d, 'hello', null)).toEqual(['WORD', 'hello']);
    expect(autoCommit(d, 'bye', null)).toBeNull();
    d = decide('SPELL', null, letter({ committed: 'A' }), NOW, CFG);
    expect(autoCommit(d, null, 'A')).toEqual(['LETTER', 'A']);
    d = decide('AUTO', NOT_SURE_WORD, WEAK_LETTER, NOW, CFG);
    expect(autoCommit(d, 'hello', 'A')).toBeNull();
  });

  it('manual capture override', () => {
    const base = decide('AUTO', NOT_SURE_WORD, letter(), NOW, CFG);
    const ok = manualOverride(base, { label: 'thank you', confidence: 0.8, confident: true, top: [['thank you', 0.8]], reason: '', started: 0, doneAt: NOW });
    expect([ok.kind, ok.label, ok.stable]).toEqual(['WORD', 'thank you', true]);
    const low = manualOverride(base, { label: 'napkin', confidence: 0.2, confident: false, top: [], reason: 'low_confidence', started: 0, doneAt: NOW });
    expect([low.kind, low.label]).toEqual(['NOT_SURE', null]);
    expect(manualOverride(base, { label: null, confidence: 0, confident: false, top: [], reason: 'no_hands_detected', started: 0, doneAt: NOW }).kind).toBe('NO_HANDS');
  });

  it('mode cycle', () => {
    expect([nextMode('AUTO'), nextMode('WORD'), nextMode('SPELL')]).toEqual(['WORD', 'SPELL', 'AUTO']);
    expect(nextMode('WORD', ['WORD'])).toBe('WORD');
  });
});

describe('text buffer (test_router.py)', () => {
  it('rendering and editing', () => {
    const tb = new TextBuffer();
    expect(tb.addWord('hello', 0) && tb.addLetter('m', 1) && tb.addLetter('y', 2)).toBe(true);
    expect(tb.text).toBe('HELLO MY');
    tb.addSpace(3); tb.addLetter('b', 4);
    expect(tb.text).toBe('HELLO MY B');
    tb.addWord('thank you', 5);
    expect(tb.text).toBe('HELLO MY B THANK YOU');
    expect(tb.deleteLast()!.text).toBe('THANK YOU');
    expect(tb.text).toBe('HELLO MY B');
    tb.clear();
    expect(tb.text).toBe(''); expect(tb.items).toEqual([]);
    expect(tb.addLetter('1', 0) || tb.addLetter('ab', 0) || tb.addWord('  ', 0)).toBe(false);
    expect(tb.addSpace(0)).toBe(false);
  });

  it('debounces automatic repeats but keeps intentional ones', () => {
    const tb = new TextBuffer(1.0);
    expect(tb.addWord('hello', 0)).toBe(true);
    expect(tb.addWord('hello', 10)).toBe(false);
    expect(tb.addWord('hello', 10.5, true)).toBe(true);
    expect(tb.text).toBe('HELLO HELLO');
    tb.clear();
    expect(tb.addLetter('l', 0)).toBe(true);
    expect(tb.addLetter('l', 0.5)).toBe(false);
    expect(tb.addLetter('l', 2.0)).toBe(true);
    expect(tb.repeatLastLetter(2.1)).toBe(true);
    expect(tb.text).toBe('LLL');
  });
});

describe('smart spacing (test_smart_spacing.py)', () => {
  // needs the Python reference env (water_backend/.venv); CI's test job has it, the Pages build does not
  it.skipIf(!existsSync(ROOT + 'water_backend/.venv/bin/python'))('uses exactly the Python vocabulary', () => {
    const py = execFileSync(ROOT + 'water_backend/.venv/bin/python', ['-c',
      'import sys; sys.path.insert(0, "water_backend"); from app.services import smart_spacing as s; print(" ".join(sorted(s._vocab)))'], { cwd: ROOT }).toString().trim();
    expect([...new Set(ss.COMMON_WORDS.map((w) => w.toUpperCase()))].sort().join(' ')).toBe(py);
  });
  it('splits runs made of known words', () => {
    expect(ss.splitRun('HELLOMYNAMEIS')).toEqual(['HELLO', 'MY', 'NAME', 'IS']);
    expect(ss.splitRun('IHAVEAHEADACHE')).toEqual(['I', 'HAVE', 'A', 'HEADACHE']);
    expect(ss.splitRun('whereisthebathroom')).toEqual(['WHERE', 'IS', 'THE', 'BATHROOM']);
  });
  it('names and known words stay whole', () => {
    for (const run of ['JONATHAN', 'OLVERA', 'CARLOS', 'MAYA', 'ANDY', 'HELLO', 'HI']) expect(ss.splitRun(run)).toEqual([run]);
  });
  it('name after an introducing word', () => {
    expect(ss.splitRun('MYNAMEISJON')).toEqual(['MY', 'NAME', 'IS', 'JON']);
    expect(ss.splitRun('IAMOLVERA')).toEqual(['I', 'AM', 'OLVERA']);
  });
  it('added words join the vocabulary', () => {
    expect(ss.splitRun('ALLIGATORHURTS')).toEqual(['ALLIGATORHURTS']);
    ss.addWords(['alligator']);
    expect(ss.splitRun('ALLIGATORHURTS')).toEqual(['ALLIGATOR', 'HURTS']);
  });
  it('buffer split keeps one item per letter', () => {
    const t = new TextBuffer();
    t.addWord('hello', 0);
    for (const c of 'IAMHERE') t.addLetter(c, 1, true);
    expect(t.splitTrailingRun(ss.splitRun)).toBe(true);
    t.addSpace(2);
    expect(t.text).toBe('HELLO I AM HERE');
    t.deleteLast(); t.deleteLast();
    expect(t.text).toBe('HELLO I AM HER');
    expect(t.trailingLetters()).toBe('HER');
    const n = new TextBuffer();
    for (const c of 'JON') n.addLetter(c, 0, true);
    expect(n.splitTrailingRun(ss.splitRun)).toBe(false);
    expect(n.text).toBe('JON');
  });
});

// ---------------------------------------------------------------- the engine, end to end on recorded landmarks
class ClockEngine extends RecognitionEngine {
  clock = 0;
  override now(): number { return this.clock; }
}

// The Python reference trace ends at the clip's last frame, so the replay must not run windows
// past it (a later window would see the final frames and can legitimately emit one more sign).
async function replay(engine: ClockEngine, clip: string, withHands: boolean) {
  const w = readJson(REFERENCE + `word_live_${clip}.json`);
  const a = readJson(REFERENCE + `alphabet_live_${clip}.json`);
  const frames = expand(w.points, w.frames);
  const states: any[] = [];
  let lastPub = -Infinity;
  for (let k = 0; k < frames.T; k++) {
    const t = w.times[k];
    engine.clock = t;
    const hand = a.frames[k];
    engine.pushFrame(t, {
      holistic: frames.data.slice(k * FRAME_SIZE, (k + 1) * FRAME_SIZE), width: hand.w, height: hand.h,
      ...(withHands ? { handSeen: true, hand: hand.points_px ? Float32Array.from(hand.points_px.flat()) : null } : {}),
    });
    await engine.idle();
    if (t - lastPub >= 1 / 20) { lastPub = t; states.push(engine.step(t)); await engine.idle(); }
  }
  engine.clock = w.times.at(-1) + 0.01;
  states.push(engine.step(engine.clock));
  return states;
}

describe('RecognitionEngine (browser bridge) on recorded clips', () => {
  let rec: SignRecognizer, alpha: AlphabetModel;
  beforeAll(async () => { [rec, alpha] = await Promise.all([loadWordRecognizer(), loadAlphabetModel()]); });

  it('word-only build (public site): commits the emitted words, schema matches ws_bridge', async () => {
    const e = new ClockEngine(rec, null);
    expect(e.modes).toEqual(['WORD']);
    const states = await replay(e, 'movie_200pm', false);
    const last = states.at(-1);
    console.log('word-only text:', JSON.stringify(last.text));
    expect(last.text).toBe('THANK YOU PLEASE');
    const keys = ['type', 't', 'mode', 'kind', 'label', 'stable', 'reason', 'alternatives', 'word', 'letter', 'text', 'commits', 'capture', 'fps', 'source', 'paused'];
    for (const k of keys) expect(last).toHaveProperty(k);
    expect(Object.keys(last.word).sort()).toEqual(['age_s', 'available', 'fresh', 'hands', 'label', 'note', 'ok', 'score', 'stable', 'top'].sort());
    expect(states.flatMap((s) => s.commits).map((c: any) => c.label)).toEqual(['thank you', 'please']);
    expect(last.letters_enabled).toBe(false);
    // letter commands are ignored without the letter model
    e.command('letter'); e.command('repeat');
    expect(e.step(e.clock + 0.05).text).toBe('THANK YOU PLEASE');
  });

  it('dual-model WORD mode gives the same words; SPELL mode commits the fingerspelled F', async () => {
    const w = new ClockEngine(rec, alpha);
    w.mode = 'WORD';
    expect((await replay(w, 'movie_200pm', true)).at(-1).text).toBe('THANK YOU PLEASE');
    const s = new ClockEngine(rec, alpha);
    s.mode = 'SPELL';
    const st = await replay(s, 'movie_200pm', true);
    console.log('SPELL text:', JSON.stringify(st.at(-1).text));
    expect(st.at(-1).text).toBe('F');
  });

  it('commands: manual capture, confirm, backspace, clear, pause keeps text editing', async () => {
    const e = new ClockEngine(rec, alpha);
    e.mode = 'WORD';
    const w = readJson(REFERENCE + 'word_live_hello.json');
    const frames = expand(w.points, w.frames);
    e.clock = w.times[0] - 0.01;
    e.command('capture');
    e.step(e.clock);
    let captured: any = null;
    for (let k = 0; k < frames.T; k++) {
      e.clock = w.times[k];
      e.pushFrame(e.clock, { holistic: frames.data.slice(k * FRAME_SIZE, (k + 1) * FRAME_SIZE), width: 1080, height: 1920 });
      await e.idle();
      const st = e.step(e.clock); await e.idle();
      if (String(st.reason).startsWith('manual')) captured = captured ?? st;
    }
    const st = e.step(e.clock + 0.01);
    expect(captured ?? st).toMatchObject({ kind: 'WORD', label: 'hello' });
    e.command('confirm'); e.step(e.clock + 0.02);
    expect(e.text.text.split(' ')).toContain('HELLO');
    e.command('pause');
    expect(e.step(e.clock + 0.03).paused).toBe(true);
    e.command('backspace');
    expect(e.step(e.clock + 0.04).text).toBe(e.text.text);
    e.command('clear'); e.command('mode');
    const p = e.step(e.clock + 0.05);
    expect(p.text).toBe('');
    expect(p.mode).toBe('WORD'); // recognition commands are dropped while paused
    e.command('resume');
    expect(e.step(e.clock + 0.06).paused).toBe(false);
  });
});

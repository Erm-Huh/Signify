/**
 * The browser equivalent of Blake_frontend/server/ws_bridge.py + UnifiedSession
 * (water_backend/app/services/unified_session.py), on one worker thread:
 *
 *   landmarks (from the vision worker) --> word:   LiveRecognizer (2 s windows every 0.5 s)
 *                                      --> letter: AlphabetStream (per hand frame)
 *   step(now) @ 20 Hz: manual capture, router.decide, client commands, auto_commit ->
 *                      TextBuffer (+ smart spacing, auto space), `state` message
 *
 * Messages use exactly the ws_bridge JSON schema, so joa_frontend/visit.html and how.html
 * render them unchanged. All timestamps are seconds on one clock shared with the camera
 * (performance.timeOrigin + performance.now(), see config.ts `nowS`).
 */
import type { LiveDecision } from '../word/live';
import { DEFAULT_LIVE_CONFIG, LiveRecognizer, classifyWindow, pushBounded, type LiveConfig } from '../word/live';
import type { SignRecognizer } from '../word/model';
import { AlphabetStream, type AlphabetModel, type AlphabetResult } from '../alphabet/model';
import type { Image3 } from '../alphabet/cv-raster';
import * as spacing from './smart-spacing';
import { TextBuffer } from './text-buffer';
import { lookalikeBlocked } from './lookalike';
import {
  DEFAULT_ROUTER_CONFIG, autoCommit, decide, manualOverride, nextMode,
  type Kind, type ManualResult, type Mode, type ModelView, type RouterConfig, type RouterDecision,
} from './router';

export const STATE_HZ = 20;
export const AUTO_SPACE_S = 1.0;
export const SKELETON_HZ = 5.0;
export const MANUAL_WINDOW_S = 2.0;
export const MANUAL_HOLD_S = 5.0;

export const COMMANDS = new Set(['mode', 'capture', 'space', 'confirm', 'word', 'letter', 'repeat', 'backspace', 'clear', 'addspace']);
const TEXT_ONLY = new Set(['backspace', 'clear', 'addspace', 'space']);
const LETTER_ONLY = new Set(['letter', 'repeat']);

export interface EngineOptions {
  live?: LiveConfig;
  router?: RouterConfig;
  source?: string;
  autoSpaceS?: number;
}

export interface Commit {
  kind: Kind;
  label: string;
}

type Json = Record<string, unknown>;

const r4 = (x: number) => Math.round(x * 1e4) / 1e4;
const r3 = (x: number) => Math.round(x * 1e3) / 1e3;

function viewJson(v: ModelView): Json {
  return {
    available: v.available, fresh: v.fresh, hands: v.hands, ok: v.ok, stable: v.stable, label: v.label,
    score: r4(v.score), top: v.top.slice(0, 3).map(([l, s]) => [l, r4(s)]),
    age_s: v.ageS === null ? null : Math.round(v.ageS * 100) / 100, note: v.note,
  };
}

interface Capture {
  state: 'idle' | 'recording' | 'processing';
  started: number;
  result: ManualResult | null;
}

export class RecognitionEngine {
  readonly word: LiveRecognizer | null;
  readonly alphabet: AlphabetStream | null;
  readonly text = new TextBuffer();
  readonly modes: Mode[];
  mode: Mode;
  paused = false;
  debug = false;
  private readonly cfg: Required<Omit<EngineOptions, 'source'>> & { source: string };
  private letter: AlphabetResult | null = null;
  private letterCommits: string[] = [];
  private lastWordDecision: LiveDecision | null = null;
  private capture: Capture = { state: 'idle', started: 0, result: null };
  private manualJob: Promise<void> | null = null;
  private cmds: string[] = [];
  private pending: Commit[] = [];
  private lastHandT = -Infinity;
  private lastAutoWord: [string, number] | null = null; // for the look-alike guard
  private frameTimes: number[] = [];
  private frameSize: [number, number] = [0, 0];
  private tSkel = 0;
  private lastState: Json | null = null;
  /** Latest-only hand frame slot (Python: queue of 1, drop-oldest). */
  private handSlot: { t: number; px: Float32Array | null } | null = null;
  private handBusy = false;
  readonly stats = { handFrames: 0, handDropped: 0, letterMs: [] as number[], wordFrames: 0 };

  constructor(wordRec: SignRecognizer | null, alphabetModel: AlphabetModel | null, opts: EngineOptions = {}) {
    this.cfg = {
      live: opts.live ?? DEFAULT_LIVE_CONFIG,
      router: opts.router ?? DEFAULT_ROUTER_CONFIG,
      source: opts.source ?? 'camera',
      autoSpaceS: opts.autoSpaceS ?? AUTO_SPACE_S,
    };
    this.word = wordRec ? new LiveRecognizer(wordRec, this.cfg.live, () => this.now()) : null;
    this.alphabet = alphabetModel ? new AlphabetStream(alphabetModel, () => this.now()) : null;
    // Only the models that are loaded can be chosen (letters off in public builds: WORD only).
    this.modes = wordRec && alphabetModel ? ['AUTO', 'WORD', 'SPELL'] : wordRec ? ['WORD'] : ['SPELL'];
    this.mode = this.modes[0]!;
    if (wordRec) spacing.addWords(wordRec.signs.map((s) => s.label));
  }

  /** Overridable clock (tests); the worker uses the shared camera clock. */
  now(): number {
    return (performance.timeOrigin + performance.now()) / 1000;
  }

  get lettersEnabled(): boolean {
    return this.alphabet !== null;
  }

  // ------------------------------------------------------------------ frames

  /** One processed camera frame: Holistic landmarks [543*3] and/or the mirrored hand (px). */
  pushFrame(t: number, frame: { holistic?: Float32Array | null; hand?: Float32Array | null; handSeen?: boolean; width: number; height: number }): void {
    if (this.paused) return;
    // fps = camera frames reaching the engine (one pipeline counts, so two graphs don't double it)
    if (frame.holistic || !this.word) {
      this.frameTimes.push(t);
      if (this.frameTimes.length > 120) this.frameTimes.shift();
    }
    this.frameSize = [frame.width, frame.height];
    if (this.word && frame.holistic) {
      this.word.push(t, frame.holistic);
      this.stats.wordFrames++;
      void this.word.tick(this.now()); // the Python loop ticks on every camera frame
    }
    if (this.alphabet && frame.handSeen !== undefined) this.submitHand(t, frame.hand ?? null);
  }

  private submitHand(t: number, px: Float32Array | null): void {
    this.stats.handFrames++;
    if (this.handSlot) this.stats.handDropped++;
    this.handSlot = { t, px };
    if (!this.handBusy) this.handJob = this.drainHand();
  }

  private handJob: Promise<void> | null = null;

  /** Resolves when no window job, hand frame or manual capture is in flight. */
  async idle(): Promise<void> {
    for (let i = 0; i < 100; i++) {
      const jobs = [this.word?.pendingJob, this.handJob, this.manualJob].filter(Boolean);
      if (!jobs.length && !this.handSlot) return;
      await Promise.allSettled(jobs);
      if (this.word) this.word.pendingJob = null;
      this.handJob = null;
      this.manualJob = null;
    }
  }

  private async drainHand(): Promise<void> {
    this.handBusy = true;
    try {
      while (this.handSlot && this.alphabet) {
        const { t, px } = this.handSlot;
        this.handSlot = null;
        const start = performance.now();
        const r = await this.alphabet.update(px, t);
        if (px) pushBounded(this.stats.letterMs, performance.now() - start); // frames with a hand (render + CNN)
        this.letter = r;
        if (r.committed) this.letterCommits.push(r.committed);
      }
    } finally {
      this.handBusy = false;
    }
  }

  // ------------------------------------------------------------------ commands

  command(cmd: string): boolean {
    if (cmd === 'pause') { this.paused = true; return true; }
    if (cmd === 'resume') { this.paused = false; return true; }
    if (!COMMANDS.has(cmd)) return false;
    if (this.cmds.length >= 32) return false;
    this.cmds.push(cmd);
    return true;
  }

  private endWord(now: number): boolean {
    const split = this.text.splitTrailingRun(spacing.splitRun);
    return this.text.addSpace(now) || split;
  }

  private addWord(label: string, now: number, manual = false): boolean {
    this.text.splitTrailingRun(spacing.splitRun);
    return this.text.addWord(label, now, manual);
  }

  private resetRepeatGuard(): void {
    this.alphabet?.resetRepeatGuard();
  }

  private drainTextOnly(now: number): void {
    for (const cmd of this.cmds.splice(0)) {
      if (!TEXT_ONLY.has(cmd)) continue;
      if (cmd === 'addspace' || cmd === 'space') this.endWord(now);
      else if (cmd === 'backspace') this.text.deleteLast();
      else if (cmd === 'clear') this.text.clear();
      this.resetRepeatGuard();
    }
  }

  private applyCommands(snap: Snapshot, now: number): Commit[] {
    const out: Commit[] = [];
    const d = snap.decision;
    for (const cmd of this.cmds.splice(0)) {
      if (!this.lettersEnabled && LETTER_ONLY.has(cmd)) continue;
      if (cmd === 'mode') this.mode = nextMode(this.mode, this.modes);
      else if (cmd === 'capture') this.startCapture(now);
      else if (cmd === 'space') {
        if (this.mode === 'SPELL' || this.text.trailingLetters()) { this.endWord(now); this.resetRepeatGuard(); }
        else this.startCapture(now);
      } else if (cmd === 'addspace') { this.endWord(now); this.resetRepeatGuard(); }
      else if (cmd === 'confirm') {
        if (d.kind === 'WORD' && d.label) {
          this.addWord(d.label, now, true);
          this.capture.result = null;
          out.push({ kind: 'WORD', label: d.label });
        } else if (d.kind === 'LETTER' && d.label) {
          this.text.addLetter(d.label, now, true);
          out.push({ kind: 'LETTER', label: d.label });
        }
      } else if (cmd === 'word') {
        const label = snap.manual?.label ? snap.manual.label : d.word.fresh && d.word.hands ? d.word.label : null;
        if (label) {
          this.addWord(label, now, true);
          this.capture.result = null;
          out.push({ kind: 'WORD', label });
        }
      } else if (cmd === 'letter') {
        if (d.letter.fresh && d.letter.hands && d.letter.label) {
          this.text.addLetter(d.letter.label, now, true);
          out.push({ kind: 'LETTER', label: d.letter.label });
        }
      } else if (cmd === 'repeat') {
        if (this.text.repeatLastLetter(now)) out.push({ kind: 'LETTER', label: '*' });
      } else if (cmd === 'backspace') { this.text.deleteLast(); this.resetRepeatGuard(); }
      else if (cmd === 'clear') { this.text.clear(); this.resetRepeatGuard(); }
    }
    return out;
  }

  // ------------------------------------------------------------------ manual capture

  startCapture(now: number): boolean {
    if (!this.word || this.capture.state !== 'idle') return false;
    this.capture = { state: 'recording', started: now, result: null };
    return true;
  }

  private tickCapture(now: number): void {
    const cap = this.capture;
    if (cap.state === 'recording' && now - cap.started >= MANUAL_WINDOW_S) {
      cap.state = 'processing';
      const started = cap.started;
      this.manualJob = this.classifyManual(started, now).then(
        (r) => { if (this.capture === cap) { cap.result = r; cap.state = 'idle'; } },
        (e) => { if (this.capture === cap) { cap.result = { label: null, confidence: 0, confident: false, top: [], reason: `error: ${e}`, started, doneAt: this.now() }; cap.state = 'idle'; } },
      );
    }
  }

  private async classifyManual(start: number, end: number): Promise<ManualResult> {
    const live = this.word!;
    const rec = live.rec;
    const { times, frames } = live.buffer.range(start, end);
    if (!times.length) return { label: null, confidence: 0, confident: false, top: [], reason: 'no_frames', started: start, doneAt: this.now() };
    const r = await classifyWindow(rec, this.cfg.live, times, frames);
    if (r.probs === null) return { label: null, confidence: 0, confident: false, top: [], reason: r.reason, started: start, doneAt: this.now() };
    const top = rec.topK(r.probs, 3).map((g) => [g.label, g.confidence] as [string, number]);
    const conf = top[0]![1];
    const confident = conf >= rec.notSureBelow && !r.partialView;
    const reason = r.partialView ? 'partial_view' : confident ? '' : 'low_confidence';
    return { label: top[0]![0], confidence: conf, confident, top, reason, started: start, doneAt: this.now() };
  }

  private manualResult(now: number): ManualResult | null {
    const r = this.capture.result;
    return r && now - r.doneAt <= MANUAL_HOLD_S ? r : null;
  }

  // ------------------------------------------------------------------ the loop

  snapshot(now: number): Snapshot {
    const word = this.word ? this.word.decision : null;
    let decision = decide(this.mode, word, this.letter, now, this.cfg.router);
    let emitted: string | null = null;
    if (word && word !== this.lastWordDecision) {
      emitted = word.justEmitted;
      this.lastWordDecision = word;
    }
    const commits = this.letterCommits.splice(0);
    const manual = this.manualResult(now);
    if (manual) decision = manualOverride(decision, manual);
    const cap = this.capture;
    const progress = cap.state === 'recording' ? Math.min(1, (now - cap.started) / MANUAL_WINDOW_S) : 0;
    return { decision, word, letter: this.letter, manual, captureState: cap.state, captureProgress: progress, wordEmitted: emitted, letterCommits: commits };
  }

  /**
   * One iteration of the bridge loop. Returns the `state` message to publish (every call;
   * the caller throttles to STATE_HZ).
   */
  step(now = this.now()): Json {
    if (this.paused) {
      this.drainTextOnly(now);
      return this.pausedState(now);
    }
    if (this.word) void this.word.tick(now);
    this.tickCapture(now);
    const snap = this.snapshot(now);
    const commits = this.applyCommands(snap, now);

    const events = [autoCommit(snap.decision, snap.wordEmitted, null), ...snap.letterCommits.map((c) => autoCommit(snap.decision, null, c))];
    for (const ev of events) {
      if (!ev) continue;
      const [kind, label] = ev;
      if (kind === 'WORD' && lookalikeBlocked(this.lastAutoWord, label, now)) continue; // ws_bridge look-alike guard
      const added = kind === 'WORD' ? this.addWord(label, now) : this.text.addLetter(label, now);
      if (added && kind === 'WORD') this.lastAutoWord = [label, now];
      if (added) commits.push({ kind, label });
    }

    if (snap.decision.letter.hands) this.lastHandT = now;
    else if (this.cfg.autoSpaceS > 0 && now - this.lastHandT >= this.cfg.autoSpaceS && this.text.trailingLetters()) {
      if (this.endWord(now)) this.resetRepeatGuard();
    }

    this.pending.push(...commits);
    const state = this.payload(snap, now);
    this.pending = [];
    state['debug'] = this.debugPayload(snap, now);
    this.lastState = state;
    return state;
  }

  private fps(now: number): number {
    return this.frameTimes.slice(-40).filter((x) => now - x <= 1.0).length;
  }

  private payload(snap: Snapshot, now: number): Json {
    const d: RouterDecision = snap.decision;
    return {
      type: 'state', t: r3(now), mode: d.mode, kind: d.kind, label: d.label, stable: d.stable, reason: d.reason,
      alternatives: d.alternatives.map(([k, l]) => [k, l]),
      word: viewJson(d.word), letter: viewJson(d.letter),
      text: this.text.text, commits: this.pending.slice(),
      capture: { state: snap.captureState, progress: r3(snap.captureProgress) },
      fps: this.fps(now), source: this.cfg.source, paused: false,
      modes: this.modes, letters_enabled: this.lettersEnabled,
    };
  }

  private pausedState(now: number): Json {
    const base: Json = this.lastState ? { ...this.lastState } : { type: 'state', mode: this.mode, word: {}, letter: {}, fps: 0 };
    delete base['debug'];
    return {
      ...base, t: r3(now), kind: 'NO_HANDS', label: null, stable: false, reason: 'camera paused', alternatives: [],
      text: this.text.text, commits: [], capture: { state: 'idle', progress: 0 }, source: this.cfg.source, paused: true, fps: 0,
      mode: this.mode, modes: this.modes, letters_enabled: this.lettersEnabled,
    };
  }

  private debugPayload(snap: Snapshot, now: number): Json {
    const [fw, fh] = this.frameSize;
    const w = snap.word;
    const out: Json = {
      frame: [fw, fh],
      word: w ? {
        state: w.state, label: w.label, conf: r4(w.confidence), stable: w.stable, reason: w.reason,
        top: w.top.slice(0, 5).map(([l, s]) => [l, r4(s)]), recent: w.emitted.slice(-6),
      } : null,
      letter: null,
    };
    const lt = snap.letter;
    if (lt) {
      let points: number[][] | null = null;
      if (lt.pointsPx && fw && fh) {
        points = [];
        for (let i = 0; i < lt.pointsPx.length; i += 2) points.push([r4(lt.pointsPx[i]! / fw), r4(lt.pointsPx[i + 1]! / fh)]);
      }
      out['letter'] = {
        hand: lt.handDetected, best: lt.best, conf: r4(lt.confidence), static_best: lt.staticBest, motion_override: lt.motionOverride,
        moving: lt.moving, passes: lt.passesThreshold, stable: lt.stable, progress: r3(lt.progress), infer_ms: Math.round(lt.inferMs * 10) / 10,
        top: lt.top.map((g) => [g.label, r4(g.confidence)]), points,
      };
      if (this.debug && lt.skeleton && now - this.tSkel >= 1 / SKELETON_HZ) {
        this.tSkel = now;
        out['skeleton_rgb'] = skeletonCopy(lt.skeleton);
      }
    }
    return out;
  }
}

function skeletonCopy(img: Image3): { width: number; height: number; data: Uint8Array } {
  return { width: img.width, height: img.height, data: img.data.slice() };
}

export interface Snapshot {
  decision: RouterDecision;
  word: LiveDecision | null;
  letter: AlphabetResult | null;
  manual: ManualResult | null;
  captureState: Capture['state'];
  captureProgress: number;
  wordEmitted: string | null;
  letterCommits: string[];
}

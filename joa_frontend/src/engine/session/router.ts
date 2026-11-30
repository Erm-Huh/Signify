/**
 * Conservative decision layer between the word and the letter model. Port of
 * water_backend/app/services/recognition_router.py. The two scores are NEVER compared:
 * each model is judged only against its own threshold; AUTO shows AMBIGUOUS when both
 * are confident and auto-commits nothing in that case.
 */
import type { LiveDecision } from '../word/live';
import type { AlphabetResult } from '../alphabet/model';

export type Mode = 'AUTO' | 'WORD' | 'SPELL';
export type Kind = 'WORD' | 'LETTER' | 'AMBIGUOUS' | 'NOT_SURE' | 'NO_HANDS';
export const MODES: Mode[] = ['AUTO', 'WORD', 'SPELL'];
export const nextMode = (m: Mode, allowed: Mode[] = MODES): Mode => allowed[(allowed.indexOf(m) + 1) % allowed.length]!;

export interface RouterConfig {
  wordMaxAgeS: number;
  letterMaxAgeS: number;
  requireStableForDisplay: boolean;
}
export const DEFAULT_ROUTER_CONFIG: RouterConfig = { wordMaxAgeS: 1.5, letterMaxAgeS: 0.5, requireStableForDisplay: false };

export interface ModelView {
  available: boolean;
  fresh: boolean;
  ageS: number | null;
  hands: boolean;
  ok: boolean;
  stable: boolean;
  label: string | null;
  score: number;
  top: [string, number][];
  note: string;
}

export interface RouterDecision {
  mode: Mode;
  kind: Kind;
  label: string | null;
  stable: boolean;
  reason: string;
  word: ModelView;
  letter: ModelView;
  alternatives: [Kind, string][];
}

const emptyView = (note: string): ModelView => ({ available: false, fresh: false, ageS: null, hands: false, ok: false, stable: false, label: null, score: 0, top: [], note });

export function wordView(d: LiveDecision | null, now: number, cfg: RouterConfig): ModelView {
  if (!d || d.state === 'waiting' || d.decidedAt <= 0) return emptyView('waiting');
  const age = now - d.tEnd;
  const fresh = age <= cfg.wordMaxAgeS;
  const hands = d.state === 'sign' || d.state === 'not_sure';
  const ok = fresh && d.state === 'sign' && (d.stable || !cfg.requireStableForDisplay);
  const label = d.state === 'sign' ? d.label : d.top[0]?.[0] ?? null;
  const note = !fresh ? 'stale' : d.reason || d.state;
  return { available: true, fresh, ageS: age, hands: hands && fresh, ok, stable: d.stable && ok, label, score: d.confidence, top: [...d.top], note };
}

export function letterView(r: AlphabetResult | null, now: number, cfg: RouterConfig): ModelView {
  if (!r) return emptyView('waiting');
  const age = now - r.timestamp;
  const fresh = age <= cfg.letterMaxAgeS;
  const hands = r.handDetected && fresh;
  const ok = hands && r.passesThreshold && (r.stable || !cfg.requireStableForDisplay);
  let note: string;
  if (!fresh) note = 'stale';
  else if (!r.handDetected) note = 'no_hand';
  else if (r.moving && !r.motionOverride) note = 'moving';
  else if (!r.passesThreshold) note = 'low_confidence';
  else note = r.stable ? 'stable' : 'holding';
  return { available: true, fresh, ageS: age, hands, ok, stable: r.stable && ok, label: r.best, score: r.confidence, top: r.top.map((g) => [g.label, g.confidence]), note };
}

export function decide(mode: Mode, word: LiveDecision | null, letter: AlphabetResult | null, now: number, cfg: RouterConfig = DEFAULT_ROUTER_CONFIG): RouterDecision {
  const w = wordView(word, now, cfg), l = letterView(letter, now, cfg);
  const anyHands = w.hands || l.hands;
  const mk = (kind: Kind, label: string | null, stable: boolean, reason: string, alternatives: [Kind, string][] = []): RouterDecision =>
    ({ mode, kind, label, stable, reason, word: w, letter: l, alternatives });
  const none = (reason: string) => mk(anyHands ? 'NOT_SURE' : 'NO_HANDS', null, false, anyHands ? reason : 'no hands visible');

  if (mode === 'WORD') return w.ok ? mk('WORD', w.label, w.stable, 'word model above its calibrated threshold') : none(`word model: ${w.note}`);
  if (mode === 'SPELL') return l.ok ? mk('LETTER', l.label, l.stable, 'letter model above its threshold') : none(`letter model: ${l.note}`);
  if (w.ok && l.ok) {
    return mk('AMBIGUOUS', null, false, 'both models are confident and there is no validated way to choose; confirm one (W / L) or switch mode',
      [['WORD', w.label ?? '?'], ['LETTER', l.label ?? '?']]);
  }
  if (w.ok) return mk('WORD', w.label, w.stable, 'only the word model is confident');
  if (l.ok) return mk('LETTER', l.label, l.stable, 'only the letter model is confident');
  return none(`word: ${w.note}; letter: ${l.note}`);
}

/** What may be appended WITHOUT a keypress (see recognition_router.auto_commit). */
export function autoCommit(d: RouterDecision, wordEmitted: string | null, letterCommitted: string | null): [Kind, string] | null {
  if (d.kind === 'WORD' && wordEmitted && d.stable && wordEmitted === d.label) return ['WORD', wordEmitted];
  if (d.kind === 'LETTER' && letterCommitted && letterCommitted === d.label) return ['LETTER', letterCommitted];
  return null;
}

export interface ManualResult {
  label: string | null;
  confidence: number;
  confident: boolean;
  top: [string, number][];
  reason: string;
  started: number;
  doneAt: number;
}

/** A SPACE capture is an explicit request for a WORD; while fresh it is the primary output. */
export function manualOverride(d: RouterDecision, m: ManualResult): RouterDecision {
  if (m.confident && m.label) {
    return { ...d, kind: 'WORD', label: m.label, stable: true, reason: 'manual 2 s capture (word model above its calibrated threshold)', alternatives: [] };
  }
  const kind: Kind = m.reason !== 'no_hands_detected' && m.reason !== 'no_frames' ? 'NOT_SURE' : 'NO_HANDS';
  return { ...d, kind, label: null, stable: false, reason: `manual capture: ${m.reason || 'low_confidence'}`, alternatives: [] };
}

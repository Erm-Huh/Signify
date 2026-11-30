/**
 * Look-alike guard, ported from Blake_frontend/server/ws_bridge.py (LOOKALIKE_S, _PAIRS,
 * lookalike_blocked). Right after a word is auto-typed, its known look-alikes (same place,
 * similar hand) are not auto-typed for LOOKALIKE_S seconds, e.g. WATER is often followed by
 * TALK while the hand is still at the chin.
 */
export const LOOKALIKE_S = 1.5;

const PAIRS: [string, string][] = [
  ['water', 'talk'], ['awake', 'wake'], ['quiet', 'shh'], ['sleep', 'nap'],
  ['pen', 'pencil'], ['lamp', 'snack'], ['finger', 'wait'], ['cry', 'cheek'],
  ['mouth', 'lips'], ['brother', 'boy'],
];

export const LOOKALIKES = new Map<string, Set<string>>();
for (const [a, b] of PAIRS) {
  if (!LOOKALIKES.has(a)) LOOKALIKES.set(a, new Set());
  if (!LOOKALIKES.has(b)) LOOKALIKES.set(b, new Set());
  LOOKALIKES.get(a)!.add(b);
  LOOKALIKES.get(b)!.add(a);
}

/** True if `label` is a look-alike of the word auto-typed less than `windowS` ago. */
export function lookalikeBlocked(last: [string, number] | null, label: string, now: number, windowS = LOOKALIKE_S): boolean {
  if (last === null || windowS <= 0) return false;
  const [prev, t] = last;
  return now - t < windowS && (LOOKALIKES.get(prev.toLowerCase())?.has(label.toLowerCase()) ?? false);
}

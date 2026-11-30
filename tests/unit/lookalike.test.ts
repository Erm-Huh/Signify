import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { LOOKALIKE_S, LOOKALIKES, lookalikeBlocked } from '../../joa_frontend/src/engine/session/lookalike';
import { ROOT } from './helpers';

describe('look-alike guard (ws_bridge.lookalike_blocked)', () => {
  it('uses the same pairs and window as the Python bridge', () => {
    const py = readFileSync(resolve(ROOT, 'Blake_frontend/server/ws_bridge.py'), 'utf8');
    const block = py.slice(py.indexOf('_PAIRS = ['), py.indexOf(']\n', py.indexOf('_PAIRS = [')));
    const pairs = [...block.matchAll(/\("([a-z]+)", "([a-z]+)"\)/g)].map((m) => [m[1]!, m[2]!] as const);
    expect(pairs.length).toBe(10);
    for (const [a, b] of pairs) { expect(LOOKALIKES.get(a)!.has(b)).toBe(true); expect(LOOKALIKES.get(b)!.has(a)).toBe(true); }
    expect(py).toContain('"SIGNBRIDGE_LOOKALIKE_S", "1.5"');
    expect(LOOKALIKE_S).toBe(1.5);
  });
  it('blocks a look-alike only inside the window, in both directions, case-insensitively', () => {
    expect(lookalikeBlocked(null, 'talk', 1)).toBe(false);
    expect(lookalikeBlocked(['water', 10], 'talk', 11.4)).toBe(true);
    expect(lookalikeBlocked(['TALK', 10], 'Water', 11.4)).toBe(true);
    expect(lookalikeBlocked(['water', 10], 'talk', 11.5)).toBe(false);
    expect(lookalikeBlocked(['water', 10], 'hello', 10.1)).toBe(false);
    expect(lookalikeBlocked(['water', 10], 'talk', 10.1, 0)).toBe(false);
  });
});

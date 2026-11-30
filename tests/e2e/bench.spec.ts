import { test } from '@playwright/test';
import { writeFileSync, mkdirSync } from 'node:fs';

// npm run bench -- runs this with BENCH=1; query = ?ep=…&delegate=… ; results go to test-results/bench-*.json
const QUERY = process.env.BENCH_QUERY ?? '';
const SECONDS = Number(process.env.BENCH_SECONDS ?? 40);

test('@hello @bench steady-state performance', async ({ page, browserName }) => {
  test.skip(!process.env.BENCH, 'set BENCH=1');
  await page.addInitScript(() => {
    window.addEventListener('signify-message', (e: Event) => {
      const m = (e as CustomEvent).detail;
      if (m.type === 'hello') (window as any).__hello = m;
      if (m.type === 'state') (window as any).__last = m;
    });
  });
  const t0 = Date.now();
  await page.goto('translate/' + QUERY);
  await page.waitForFunction(() => (window as any).__hello, null, { timeout: 120_000 });
  const readyMs = Date.now() - t0;
  await page.waitForTimeout(SECONDS * 1000);
  const r = await page.evaluate(() => ({ hello: (window as any).__hello, last: (window as any).__last, ua: navigator.userAgent,
    heap: (performance as any).memory ? Math.round((performance as any).memory.usedJSHeapSize / 1048576) : null }));
  const out = { query: QUERY, browserName, headed: !!process.env.HEADED, readyMs, ua: r.ua, page_heap_mb: r.heap, hello: r.hello, metrics: r.last?.metrics, text: r.last?.text };
  mkdirSync('docs/validation', { recursive: true });
  writeFileSync(`docs/validation/bench-${browserName}${QUERY.replace(/[^a-z0-9]+/gi, '_')}${process.env.HEADED ? '-headed' : ''}.json`, JSON.stringify(out, null, 1));
  console.log(JSON.stringify({ readyMs, page_heap_mb: r.heap, ...r.last?.metrics, text: r.last?.text }));
});

import { expect, test, type Page } from '@playwright/test';

/** Collect every engine message the page sees (LocalBridge also dispatches them as window events). */
async function record(page: Page) {
  await page.addInitScript(() => {
    (window as any).__msgs = [];
    window.addEventListener('signify-message', (e: Event) => {
      const m = (e as CustomEvent).detail;
      const keep = (window as any).__msgs as any[];
      if (m.type !== 'state' || m.commits?.length || keep.length % 10 === 0 || !keep.some((x) => x.type === 'state')) keep.push(m);
      (window as any).__last = m;
    });
  });
}
const last = (page: Page) => page.evaluate(() => (window as any).__last);
const msgs = (page: Page) => page.evaluate(() => (window as any).__msgs as any[]);

function trackRequests(page: Page) {
  const external: string[] = [];
  const uploads: string[] = [];
  page.on('request', (r) => {
    const u = new URL(r.url());
    if (u.protocol === 'data:' || u.protocol === 'blob:') return;
    if (u.hostname !== 'localhost' && !/^fonts\.(googleapis|gstatic)\.com$/.test(u.hostname)) external.push(r.url());
    if (r.method() !== 'GET') uploads.push(`${r.method()} ${r.url()}`);
  });
  return { external, uploads };
}

test('@hello on-device recognition commits HELLO from the camera, nothing leaves the page', async ({ page }) => {
  const net = trackRequests(page);
  await record(page);
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log('[page]', m.text()); });
  const t0 = Date.now();
  await page.goto('visit.html');
  await expect(page.getByText('Recognition runs on this device')).toBeVisible();
  const ready = Date.now() - t0;
  await expect.poll(async () => (await last(page))?.text ?? '', { timeout: 150_000, intervals: [1000] }).toContain('HELLO');
  const s = await last(page);
  const hello = (await msgs(page)).find((m) => m.type === 'hello');
  console.log('ready after', ready, 'ms; hello', JSON.stringify(hello));
  console.log('metrics', JSON.stringify(s.metrics));
  expect(s.mode).toBe('WORD');
  expect(s.letters_enabled).toBe(false);
  expect(net.external).toEqual([]);
  expect(net.uploads).toEqual([]);
  // the committed sign is in the sentence box too
  await expect(page.locator('#compose')).toHaveValue(/hello/i);
});

test('@hello pause releases the camera and resume reopens it', async ({ page }) => {
  await record(page);
  await page.goto('visit.html');
  await expect(page.getByText('Recognition runs on this device')).toBeVisible();
  await page.getByRole('button', { name: 'Pause camera' }).click();
  await expect.poll(async () => (await last(page))?.paused).toBe(true);
  expect(await page.evaluate(() => !!(document.getElementById('preview-video') as HTMLVideoElement).srcObject)).toBe(false);
  await page.getByRole('button', { name: 'Turn camera back on' }).first().click();
  await expect.poll(async () => (await last(page))?.paused).toBe(false);
  await expect.poll(() => page.evaluate(() => !!(document.getElementById('preview-video') as HTMLVideoElement).srcObject)).toBe(true);
});

// A looping laptop-webcam clip (thank you, please, F). This only checks that both real words are
// committed at least once; the full sentence also contains look-alikes ("bad", "can"), as does the
// Python bridge on the same looping clip (docs/BROWSER_MIGRATION.md, "Live comparison").
test('@movie live clip: THANK YOU and PLEASE are both committed', async ({ page }) => {
  await record(page);
  await page.goto('visit.html');
  await expect(page.getByText('Recognition runs on this device')).toBeVisible();
  await expect.poll(async () => (await last(page))?.text ?? '', { timeout: 150_000, intervals: [1000] }).toMatch(/THANK YOU.*PLEASE|PLEASE.*THANK YOU/);
  const commits = (await msgs(page)).flatMap((m) => m.commits ?? []).map((c: any) => c.label);
  console.log('commits', commits, 'text', (await last(page)).text);
  console.log('metrics', JSON.stringify((await last(page)).metrics));
});

test('@hello how.html live viewer: camera only after a click, then live state from this device', async ({ page }) => {
  await record(page);
  await page.goto('how.html');
  const hood = page.locator('signify-hood');
  await expect(hood.getByRole('button', { name: 'start camera' })).toBeVisible();
  expect(await last(page)).toBeUndefined(); // nothing running before the click
  await hood.getByRole('button', { name: 'start camera' }).click();
  await expect(hood.getByText('running on this device')).toBeVisible();
  await expect.poll(async () => (await last(page))?.debug?.word?.state ?? 'none', { timeout: 120_000 }).not.toBe('none');
});

test('@webkit WebKit: models and MediaPipe start; camera state is reported (no crash, no retry loop)', async ({ page }) => {
  await record(page);
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') console.log('[webkit]', m.text()); });
  test.setTimeout(300_000);
  await page.goto('visit.html');
  try {
    await expect.poll(async () => (await msgs(page)).map((m) => m.type).join(','), { timeout: 240_000 }).toMatch(/hello/);
  } finally {
    console.log('webkit startup steps', JSON.stringify((await msgs(page)).filter((m) => m.type !== 'state').map((m) => m.stage ?? m.type)));
  }
  const all = await msgs(page);
  const hello = all.find((m) => m.type === 'hello');
  const err = all.find((m) => m.type === 'error');
  console.log('webkit hello', JSON.stringify({ ep: hello?.ep, load: hello?.load, graphs: hello?.graphs, camera_ms: hello?.camera_ms }), 'error', err?.error);
  expect(hello?.load?.total_ms).toBeGreaterThan(0); // the word model loaded and ran its warm-up in WebKit
  expect(errors).toEqual([]);
  if (!err) await expect.poll(async () => (await last(page))?.type).toBe('state');
});

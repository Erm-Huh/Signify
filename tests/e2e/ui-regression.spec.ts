import { expect, test, type Page } from '@playwright/test';

// Regression check for the existing site with the on-device engine (default, no Python running):
// navigation, the conversation (dialogue) flow, top-3 in the engine state and on how.html,
// manual corrections (Undo / Start over / editing / Fix name), the visit history and text to speech.

/** Record every state text the page receives, the latest message, and every utterance spoken. */
async function instrument(page: Page) {
  await page.addInitScript(() => {
    const w = window as any;
    w.__texts = [] as { t: number; text: string }[];
    w.__spoken = [] as string[];
    window.addEventListener('signify-message', (e: Event) => {
      const m = (e as CustomEvent).detail;
      if (m.type !== 'state') return;
      w.__last = m;
      const prev = w.__texts[w.__texts.length - 1];
      if (!prev || prev.text !== m.text) w.__texts.push({ t: performance.now(), text: m.text });
    });
    // Headless browsers have no audio voices: replace speak() with a recorder that "finishes" at once.
    const synth = {
      speaking: false, pending: false, paused: false,
      getVoices: () => [], cancel() {}, pause() {}, resume() {},
      speak(u: any) { w.__spoken.push(u.text); setTimeout(() => u.onend && u.onend(new Event('end')), 10); },
      addEventListener() {}, removeEventListener() {},
    };
    Object.defineProperty(window, 'speechSynthesis', { value: synth, configurable: true });
    if (!('SpeechSynthesisUtterance' in window)) (w as any).SpeechSynthesisUtterance = class { text: string; constructor(t: string) { this.text = t; } };
  });
}
const ev = <T,>(page: Page, f: string) => page.evaluate(f) as Promise<T>;

test('@hello every page loads and the main navigation links work', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('/');
  await expect(page.locator('h1')).toContainText('Nobody should have to wait');
  const nav = page.getByRole('navigation', { name: 'Main' });
  for (const [href, h1] of [['/why/', 'waiting for an interpreter'], ['/how/', 'How it works'], ['/team/', 'The team'], ['/', 'Nobody should']] as const) {
    await nav.locator(`a[href="${href}"]`).click();
    await expect(page).toHaveURL((u) => u.pathname === href);
    await expect(page.locator('h1')).toContainText(h1);
  }
  await nav.locator('a[href="/translate/"]').click();
  await expect(page).toHaveURL((u) => u.pathname === '/translate/');
  await expect(page.getByText('Recognition runs on this device')).toBeVisible();
  expect(errors).toEqual([]);
});

test('@hello old joa_frontend URLs redirect to the new ones, keeping the query and hash', async ({ page }) => {
  for (const [from, to] of [['joa_frontend/visit.html?debug=1#x', '/translate/'], ['joa_frontend/how.html', '/how/'], ['joa_frontend/why.html', '/why/'],
    ['joa_frontend/team.html', '/team/'], ['joa_frontend/index.html', '/'], ['joa_frontend/', '/']] as const) {
    await page.goto(from);
    await expect(page).toHaveURL((u) => u.pathname === to);
    if (from.includes('?')) await expect(page).toHaveURL((u) => u.search === '?debug=1' && u.hash === '#x');
  }
});

test('@hello Translate: sign → top-3 → sentence → corrections → speak → history', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await instrument(page);
  await page.goto('translate/');
  await expect(page.getByText('Recognition runs on this device')).toBeVisible();

  // Top-3: the engine state carries the word model's ranked guesses (<= 3, sorted, scores 0..1).
  await expect.poll(() => ev<number>(page, '(window.__last?.word?.top || []).length'), { timeout: 120_000 }).toBeGreaterThan(0);
  const top = await ev<[string, number][]>(page, 'window.__last.word.top');
  expect(top.length).toBeLessThanOrEqual(3);
  for (let i = 1; i < top.length; i++) expect(top[i - 1]![1]).toBeGreaterThanOrEqual(top[i]![1]);
  for (const [l, s] of top) { expect(typeof l).toBe('string'); expect(s).toBeGreaterThanOrEqual(0); expect(s).toBeLessThanOrEqual(1); }

  // A sign is committed and appears in the sentence box.
  const compose = page.locator('#compose');
  await expect.poll(() => ev<boolean>(page, `(window.__texts || []).some((x) => /HELLO/.test(x.text))`), { timeout: 150_000, intervals: [1000] }).toBe(true);
  await expect(compose).toHaveValue(/hello/i, { timeout: 10_000 });

  // Undo = backspace in the engine: the engine's text loses the last word.
  let t0 = await ev<number>(page, 'performance.now()');
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect.poll(() => ev<boolean>(page, `window.__texts.some((x) => x.t > ${t0} && !/HELLO/.test(x.text))`)).toBe(true);

  // Typed correction + Undo removes the last typed word; Start over empties the box (and clears the engine).
  await compose.fill('I have a appointment');
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(compose).toHaveValue('I have a');
  await page.getByRole('button', { name: 'Start over' }).click();
  await expect(compose).toHaveValue('');
  expect(await ev<string>(page, 'window.__last.text.trim()')).toBe('');

  // Manual correction by typing, then Say it: spoken, added to the conversation and the visit history.
  await compose.fill('I have an appointment at noon');
  await page.getByRole('button', { name: 'Say it' }).click();
  await expect.poll(() => ev<string[]>(page, 'window.__spoken')).toContain('I have an appointment at noon.');
  await expect(page.locator('#thread')).toContainText('I have an appointment at noon.');
  const history = page.locator('section', { has: page.getByRole('heading', { name: 'Your visit so far' }) });
  await expect(history).toContainText('Front desk');
  await expect(history).toContainText('I have an appointment at noon.');

  // Tap-to-say phrase: spoken and kept in the conversation and the history. (Stops change from what the
  // staff member says, via the microphone, so that part isn't driven here.)
  await page.getByRole('button', { name: 'I’m here to check in' }).click();
  await expect.poll(() => ev<string[]>(page, 'window.__spoken')).toContain('I’m here to check in');
  await expect(page.locator('#thread')).toContainText('I’m here to check in');
  await expect(history).toContainText('I’m here to check in');
  await expect(history).toContainText('I have an appointment at noon.');

  // Smart sentence (from JOA-UI): ASL-order words get a natural English suggestion; Say this speaks it.
  await compose.fill('where potty');
  await expect(page.getByText('Where’s the bathroom?')).toBeVisible();
  await page.getByRole('button', { name: 'Say this' }).click();
  await expect.poll(() => ev<string[]>(page, 'window.__spoken')).toContain('Where’s the bathroom?');

  // Fix name.
  await page.getByRole('button', { name: 'Fix name' }).click();
  await page.getByLabel('Their name').fill('Dr. Patel');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByText(/Dr\. Patel/).first()).toBeVisible();

  expect(errors).toEqual([]);
});

test('@hello how.html shows the live top guesses as bars', async ({ page }) => {
  await instrument(page);
  await page.goto('how/');
  const hood = page.locator('signify-hood');
  await hood.getByRole('button', { name: 'start camera' }).click();
  await expect.poll(() => ev<number>(page, '(window.__last?.debug?.word?.top || []).length'), { timeout: 120_000 }).toBeGreaterThan(0);
  const bars = await page.evaluate(() => {
    const root = document.querySelector('signify-hood')!.shadowRoot!;
    return (root.getElementById('wordBars')?.textContent || '').trim();
  });
  expect(bars.length).toBeGreaterThan(0);
});

import { expect, test, type Page } from '@playwright/test';

// The Team page's "Get in touch" form posts to Formspree. Formspree is mocked here; nothing is sent.
const ENDPOINT = 'https://formspree.io/f/testform1';
const form = (page: Page) => page.locator('form', { has: page.getByRole('heading', { name: 'Get in touch' }) });

async function open(page: Page, contact?: Record<string, unknown>) {
  if (contact) await page.addInitScript((c) => { (window as any).__signifyContact = c; }, contact);
  await page.goto('team/');
  await expect(form(page)).toBeVisible();
}

test('@hello contact form: not connected yet → Send disabled, no request, honest note, medical warning', async ({ page }) => {
  let posted = 0;
  await page.route('https://formspree.io/**', (r) => { posted++; return r.abort(); });
  await open(page);
  await expect(form(page)).toContainText('don’t include medical details or any patient information');
  await expect(form(page)).toContainText('isn’t connected yet');
  await expect(form(page).getByRole('button', { name: 'Send' })).toBeDisabled();
  expect(posted).toBe(0);
});

test('@hello contact form: validation, spam guards, loading state, real success and error messages', async ({ page }) => {
  const bodies: any[] = [];
  let reply: 'ok' | 'reject' | 'offline' = 'ok';
  await page.route('https://formspree.io/**', async (r) => {
    expect(r.request().url()).toBe(ENDPOINT);
    bodies.push(r.request().postDataJSON());
    if (reply === 'offline') return r.abort('internetdisconnected');
    await new Promise((res) => setTimeout(res, 600)); // long enough to see the loading state
    return reply === 'ok'
      ? r.fulfill({ status: 200, contentType: 'application/json', body: '{"ok":true}' })
      : r.fulfill({ status: 422, contentType: 'application/json', body: '{"errors":[{"message":"should be an email"}]}' });
  });
  await open(page, { formspreeId: 'testform1', emailReady: true });
  const f = form(page);
  const send = f.getByRole('button', { name: /Send|Sending/ });
  await expect(f).toContainText('delivered by Formspree');

  // Validation: nothing is posted until both fields are valid.
  await send.click();
  await expect(f).toContainText('Please enter your email address.');
  await expect(f).toContainText('Please write a message.');
  await expect(f.getByLabel('Email')).toHaveAttribute('aria-invalid', 'true');
  await f.getByLabel('Email').fill('not-an-email');
  await f.getByLabel('Message').fill('short');
  await send.click();
  await expect(f).toContainText('Please enter a valid email address');
  await expect(f).toContainText('at least 10 characters');
  expect(bodies).toEqual([]);

  // Spam guard: a submit within 3 s of opening the page is held back (people take longer).
  await f.getByLabel('Email').fill('visitor@example.com');
  await f.getByLabel('Message').fill('We would like to pilot Signify at our clinic.');
  const quick = await page.evaluate(() => performance.now() < 3000);
  if (quick) { await send.click(); await expect(f).toContainText('Please wait a moment'); expect(bodies).toEqual([]); }
  await page.waitForTimeout(3100);

  // Server-side rejection: shown as an error, fields kept.
  reply = 'reject';
  await send.click();
  await expect(f.getByRole('button', { name: 'Sending…' })).toBeDisabled();
  await expect(f.getByRole('alert')).toContainText('Your message was not sent: should be an email');
  await expect(f.getByRole('alert')).toContainText('contact@usesignify.com');
  await expect(f.getByLabel('Message')).toHaveValue('We would like to pilot Signify at our clinic.');

  // Network failure.
  reply = 'offline';
  await send.click();
  await expect(f.getByRole('alert')).toContainText('Check your internet connection');

  // Success: only after Formspree answers 200.
  reply = 'ok';
  await send.click();
  await expect(f.getByRole('button', { name: 'Sending…' })).toBeVisible();
  await expect(f.getByRole('status')).toContainText('Thanks, your message was sent. We’ll reply to visitor@example.com.');
  expect(bodies.at(-1)).toEqual({ email: 'visitor@example.com', message: 'We would like to pilot Signify at our clinic.', _subject: 'Signify website: new message', _gotcha: '' });

  // A second message straight away is rate-limited in the page.
  await f.getByRole('button', { name: 'Send another message' }).click();
  await f.getByLabel('Email').fill('visitor@example.com');
  await f.getByLabel('Message').fill('And one more question about pricing.');
  const before = bodies.length;
  await send.click();
  await expect(f.getByRole('alert')).toContainText('You just sent a message');
  expect(bodies.length).toBe(before);
});

test('@hello contact form: honeypot filled (a bot) → nothing is posted', async ({ page }) => {
  let posted = 0;
  await page.route('https://formspree.io/**', (r) => { posted++; return r.fulfill({ status: 200, body: '{}' }); });
  await open(page, { formspreeId: 'testform1' });
  const f = form(page);
  await f.getByLabel('Email').fill('bot@example.com');
  await f.getByLabel('Message').fill('Buy cheap things now at our site');
  await page.locator('#hp-site').fill('https://spam.example', { force: true });
  await page.waitForTimeout(3100);
  await f.getByRole('button', { name: 'Send' }).click();
  await expect(f.getByRole('status')).toBeVisible();
  expect(posted).toBe(0);
});

test('@hello public pages describe the current site: browser recognition, no laptop, no A–Z on this site', async ({ page }) => {
  await page.goto('team/');
  const road = page.locator('section', { has: page.getByRole('heading', { name: 'Roadmap' }) });
  for (const t of ['Browser-based AI', 'Reliable & Accessible', 'Continuous Signing', 'Accessible Everywhere']) await expect(road).toContainText(t);
  await expect(road).toContainText('No installation or dedicated inference server required.');
  const stale = /all running on one laptop|Cloud processing|Local MVP|The laptop reads|250 \+ A–Z|natural ElevenLabs voice|Wireframe only|Word \+ letter models|tablet you already have/;
  for (const p of ['/', 'why/', 'how/', 'team/', 'translate/']) {
    await page.goto(p);
    expect(await page.locator('body').innerText(), p).not.toMatch(stale);
  }
});

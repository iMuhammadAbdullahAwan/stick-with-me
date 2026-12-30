// A real browser goes through the whole trip: photo, sheet, change, publish, gift, download.
import test from 'node:test'; import assert from 'node:assert/strict'; import fs from 'node:fs'; import path from 'node:path'; import { start, ready, PHOTO, DOG, root } from './browser.mjs';
const T = await start(); test.after(T.stop); let url;
test('photos become a pack that opens on another phone', async () => {
  const g = await T.page(); await g.goto(T.at + 'make.html'); await g.setInputFiles('#files', DOG); await ready(g); assert.ok(await g.evaluate(() => __swm.stickers.length) >= 3);
  await g.locator('#grid li .see').first().click(); await g.fill('#txt', 'Jom!'); await g.click('#move [data-v=hop]'); await g.click('#done'); await g.fill('#pet', 'Leo'); await g.click('#publish'); await g.waitForURL(/pack\.html#/); url = g.url();
  const f = await T.page(); await f.goto(url); await f.waitForSelector('.pay'); assert.equal(await f.locator('.free').count(), 3); await f.click('button[type=submit]'); await f.waitForSelector('text=Thank you!'); assert.equal(await f.locator('.lock').count(), 0);
  const [d] = await Promise.all([f.waitForEvent('download'), f.click('text=Save all stickers')]), z = fs.readFileSync(await d.path()); assert.equal(z.subarray(0, 4).toString('latin1'), 'PK\x03\x04'); assert.deepEqual(T.errors, []);
});
test('every file fits the chat apps', async () => { const g = await T.page(); await g.goto(T.at + 'make.html'); await g.setInputFiles('#files', DOG); await ready(g); const f = await g.evaluate(async () => { __swm.stickers[0].move = 'wiggle'; const m = await import('./js/maker.js'); return (await m.allFiles()).map(f => ({ n: f.data.length, moves: f.moves, id: String.fromCharCode(...f.data.slice(0, 4), ...f.data.slice(8, 12)) })); }); for (const x of f) { assert.equal(x.id, 'RIFFWEBP'); assert.ok(x.n <= (x.moves ? 500 : 100) * 1024, String(x.n)); } });
test('an unclean cut-out is left out until the person says to use it', async () => { // this cat's face runs out of the photo on three sides
  const g = await T.page(); await g.goto(T.at + 'make.html', { waitUntil: 'networkidle' }); await g.setInputFiles('#files', PHOTO); await ready(g);
  assert.equal(await g.evaluate(() => __swm.photos[0].why), 'Cut-out is not clean'); assert.equal(await g.evaluate(() => __swm.stickers.length), 0); assert.ok(await g.locator('#err').isVisible());
  await g.click('text=Use anyway'); await ready(g); assert.ok(await g.evaluate(() => __swm.stickers.length) >= 3); assert.ok(await g.locator('#sheetBox').isVisible()); assert.ok(!await g.locator('#err').isVisible(), 'the old message must go away');
});
test('a photo with no pet, a broken file and a copy are left out with a reason', async () => {
  const g = await T.page(); await g.goto(T.at + 'make.html', { waitUntil: 'networkidle' }); await g.evaluate(() => { __swm.limits.poor = 0; }); // so that only the copy rule can drop the second photo
  await g.setInputFiles('#files', [...['chelsea.jpg', 'chelsea-again.jpg', 'coffee.jpg'].map(n => ({ name: n, mimeType: 'image/jpeg', buffer: fs.readFileSync(path.join(root, 'test/files', n)) })), { name: 'broken.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a photo') }]); await ready(g);
  const why = await g.evaluate(() => Object.fromEntries(__swm.photos.map(p => [p.name, p.ok ? 'used' : p.why]))); assert.equal(why['coffee.jpg'], 'No cat or dog found'); assert.equal(why['broken.jpg'], 'This file could not be opened'); assert.equal(Object.values(why).filter(x => x === 'used').length, 1); assert.ok(Object.values(why).includes('Almost the same as another photo'));
});
test('no page is wider than a small phone', async () => { const g = await T.page({ viewport: { width: 320, height: 640 } }); for (const p of ['index.html', 'make.html', 'pack.html', 'vote.html', 'pack.html#' + url.split('#')[1]]) { await g.goto('about:blank'); await g.goto(T.at + p); await g.waitForTimeout(400); assert.ok(await g.evaluate(() => document.documentElement.scrollWidth <= innerWidth), p); } });
test('a friend can stop in the middle of the vote, come back, and get a code that holds every pick', async () => {
  const g = await T.page(), pic = fs.readFileSync(path.join(root, 'web/packs/milo/01-selamat-pagi.webp')), pairs = Array.from({ length: 30 }, (_, i) => [`${i}a.webp`, `${i}b.webp`]), AL = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
  await g.route('**/vote/*', r => r.request().url().endsWith('pairs.json') ? r.fulfill({ json: { set: 't', credit: 'Test', skip: [3, 7], pairs } }) : r.fulfill({ body: pic, contentType: 'image/webp' }));
  const tap = async i => { await g.waitForFunction(i => document.querySelector('.prog')?.ariaValueNow == Math.round(i / 27 * 100) && document.querySelectorAll('.two button:not(.hit)').length === 2, i); await g.locator('.two button').nth(i % 2).click(); };
  await g.goto(T.at + 'vote.html'); for (let i = 0; i < 10; i++) await tap(i); await g.waitForFunction(() => JSON.parse(localStorage.getItem('swm-vote')).picks.length === 10); const before = await g.evaluate(() => JSON.parse(localStorage.getItem('swm-vote')));
  await g.reload(); for (let i = 10; i < 27; i++) await tap(i); await g.waitForSelector('.code');
  const [k, who, body] = (await g.textContent('.code')).split('.'), got = body.match(/../g).map(t => AL.indexOf(t[0]) * 32 + AL.indexOf(t[1])).map(q => [q >> 1, !!(q & 1)]);
  assert.equal(k, 'SWM1'); assert.equal(who, before.who); assert.equal(got.length, 27); assert.deepEqual(got.slice(0, 10), before.picks); assert.ok(got.every(([p]) => p !== 3 && p !== 7)); assert.equal(new Set(got.map(([p]) => p)).size, 24);
  const next = g.locator('button', { hasText: /Another person|Press again/ }); await next.click(); assert.ok(await g.locator('.code').isVisible()); await next.click(); await tap(0); await g.waitForFunction(() => JSON.parse(localStorage.getItem('swm-vote'))?.picks?.length === 1); assert.notEqual(await g.evaluate(() => JSON.parse(localStorage.getItem('swm-vote')).who), who); assert.deepEqual(T.errors, []);
});
test('a first visit to the maker stays under 7 MB, and still works when the packed file is missing', async () => {
  const g = await T.page(); let sum = 0, plain = false; g.on('response', async r => { if (r.url().endsWith('.wasm')) plain ||= r.url().includes('ort-'); sum += (await r.body().catch(() => [])).length; });
  await g.goto(T.at + 'make.html', { waitUntil: 'networkidle' }); await g.setInputFiles('#files', DOG); await ready(g); await g.waitForTimeout(300); assert.ok(sum > 5e6 && sum < 7e6, String(sum)); assert.equal(plain, false);
  const h = await T.page(); await h.route('**/*.wasm.gz', r => r.fulfill({ status: 404 })); await h.goto(T.at + 'make.html'); await h.setInputFiles('#files', DOG); await ready(h); assert.ok(await h.evaluate(() => __swm.stickers.length) >= 3); assert.deepEqual(T.errors, []);
});

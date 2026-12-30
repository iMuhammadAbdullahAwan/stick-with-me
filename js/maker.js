import { petLayer, draw, headOK, pixels, tray, INKS, MOVES } from './sticker.js';
import { still, moving } from './webp.js'; import { zip } from './zip.js'; import { CAPTIONS, say } from './captions.js';
import { sortPhotos, LIMITS } from './rules.js'; import { liking } from './cut.js'; import { publish, online, saveFile, slug } from './store.js';
const $ = s => document.querySelector(s), el = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
const S = { photos: [], stickers: [], lang: 'en', n: 0, limits: LIMITS, made: false }; window.__swm = S;
fetch('models/limits.json').then(r => r.ok && r.json()).then(l => { if (l) S.limits = { ...LIMITS, ...l }; }).catch(() => {});

// ---- the worker that finds the pet
let taste = null; fetch('models/like.json').then(r => r.ok ? r.json() : null).then(l => { taste = l; }).catch(() => {});
const jobs = new Map(); let W, jid = 0;
function worker() { if (W) return W; W = new Worker(new URL('./cut.worker.js', import.meta.url), { type: 'module' }); W.onmessage = ({ data }) => { const j = jobs.get(data.id); jobs.delete(data.id); data.ok ? j.ok(data.r) : j.no(new Error(data.error)); }; W.onerror = () => { for (const j of jobs.values()) j.no(new Error('The pet finder could not start')); jobs.clear(); W = null; }; return W; }
const ask = img => new Promise((ok, no) => { const id = ++jid; jobs.set(id, { ok, no }); worker().postMessage({ id, img }, img ? [img.data.buffer] : []); });
const oops = m => { $('#err').textContent = m || ''; $('#err').hidden = !m; };

async function decode(file) {
  const b = await createImageBitmap(file, { imageOrientation: 'from-image' }), k = Math.min(1, 1280 / Math.max(b.width, b.height)), c = el('canvas', { width: Math.max(1, Math.round(b.width * k)), height: Math.max(1, Math.round(b.height * k)) }), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high'; g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.drawImage(b, 0, 0, c.width, c.height); b.close?.(); return c;
}
export async function addFiles(files) {
  oops(''); files = [...files].filter(f => f.type.startsWith('image/') || /\.(jpe?g|png|webp|heic|avif|gif)$/i.test(f.name)); if (!files.length) return oops('These files are not photos. Choose JPG, PNG or WebP pictures.');
  const room = 20 - S.photos.length; if (files.length > room) { oops(room > 0 ? `A pack takes 20 photos at most, so only the first ${room} were added.` : 'This pack already has 20 photos.'); files = files.slice(0, Math.max(0, room)); }
  const fresh = files.map(f => ({ id: ++S.n, name: f.name, file: f })); S.photos.push(...fresh); $('#photoBox').hidden = false; $('#drop').hidden = S.photos.length > 0; $('#start .acts').hidden = true; showPhotos();
  for (const p of fresh) {
    try { p.photo = await decode(p.file); showPhotos(); const im = p.photo.getContext('2d').getImageData(0, 0, p.photo.width, p.photo.height); p.cut = await ask(im); p.like = p.cut.found ? .35 * Math.max(-3, Math.min(3, liking(taste, p.cut.reads))) : 0; }
    catch (e) { console.error(e); p.fail = true; p.ok = false; p.why = p.photo ? 'Something went wrong, try again' : 'This file could not be opened'; }
    p.file = null; const kept = sortPhotos(S.photos, S.limits); showPhotos(); if (!S.touched) build(kept); else addTo(kept);
  }
  if (!S.stickers.length) oops('No sticker could be made from these photos. Try a sharp photo where the whole face shows.');
}
function showPhotos() {
  const wait = S.photos.filter(p => !p.cut && !p.fail).length;
  $('#photos').replaceChildren(...S.photos.map(p => {
    const pic = el('div', { className: 'pic' + (p.cut || p.fail ? '' : ' busy') }); if (p.photo) { const c = el('canvas', { width: 208, height: 208 }), g = c.getContext('2d'), s = Math.min(p.photo.width, p.photo.height); g.drawImage(p.photo, (p.photo.width - s) / 2, (p.photo.height - s) / 2, s, s, 0, 0, 208, 208); pic.append(c); }
    const box = el('div', { className: 'photo' + ((p.cut || p.fail) && !p.ok ? ' off' : '') }, pic, el('span', { className: 'say ' + (p.ok && !p.look ? 'ok' : 'no'), textContent: p.cut || p.fail ? (p.best && p.ok && !p.look ? 'Best photo' : p.why) : 'Looking…' }));
    if (p.cut && !p.ok && p.cut.found) box.append(el('button', { type: 'button', textContent: 'Use anyway', onclick: () => { oops(''); p.forced = true; const kept = sortPhotos(S.photos, S.limits); showPhotos(); S.touched ? addTo(kept) : build(kept); } })); return box;
  }));
  const ok = S.photos.filter(p => p.ok).length, off = S.photos.filter(p => (p.cut || p.fail) && !p.ok).length; $('#sum').textContent = wait ? `Looking at ${wait} more photo${wait > 1 ? 's' : ''}…` : `${ok} used, ${off} left out.`;
}

// ---- building the sheet
const inks = Object.keys(INKS), capFor = i => CAPTIONS[i % CAPTIONS.length].id, langAt = i => S.lang === 'mix' ? (i % 2 ? 'ms' : 'en') : S.lang;
function plan(kept) { // whole pets first, then faces, until the sheet is full enough
  const want = Math.min(12, Math.max(6, kept.length)), out = kept.map(p => ({ p, part: 'body' })); for (const p of kept) if (out.length < want && headOK(p.cut)) out.push({ p, part: 'face' });
  for (const p of kept) for (const part of ['body', 'face']) if (out.length < Math.min(want, 4 * kept.length) && (part === 'body' || headOK(p.cut))) out.push({ p, part, again: true }); return out.slice(0, 20);
}
const LOOKS = ['words', 'words', 'bubble', 'words', 'plain', 'bubble'];
function mkSticker(x, i) { return { id: ++S.n, photo: x.p.id, part: x.part, look: LOOKS[i % LOOKS.length], cap: capFor(i), text: say(capFor(i), langAt(i)), ink: inks[i % 5], move: 'none', tilt: [-3, 3, 0, -4, 2][i % 5] }; }
function build(kept) { S.stickers = plan(kept).map(mkSticker); showSheet(); }
function addTo(kept) { for (const p of kept) if (!S.stickers.some(s => s.photo === p.id) && S.stickers.length < 30) S.stickers.push(mkSticker({ p, part: 'body' }, S.stickers.length)); showSheet(); }
const layers = new Map(); // pet layers are reused until the edge is changed
function layer(p, part) { const k = `${p.id}/${part}/${p.edits || 0}`; if (!layers.has(k)) layers.set(k, petLayer(p.photo, p.cut, part)); return layers.get(k); }
export function render(s, pose) { const p = S.photos.find(q => q.id === s.photo); return draw({ pet: layer(p, s.part), cut: p.cut, look: s.look, text: s.text, ink: s.ink, part: s.part, tilt: s.tilt, pose }); }
let fontsReady = document.fonts ? Promise.all([document.fonts.load('800 40px "Baloo 2"'), document.fonts.load('400 16px Figtree')]).catch(() => {}) : Promise.resolve();
let turn = 0;
async function showSheet() {
  const me = ++turn; await fontsReady; const n = S.stickers.length; $('#sheetBox').hidden = $('#who').hidden = $('#foot').hidden = !n; $('#count').textContent = `${n} sticker${n === 1 ? '' : 's'}`; $('#publish').disabled = $('#save').disabled = n < 1;
  const items = S.stickers.map((s, i) => { const b = el('button', { type: 'button', className: 'see', onclick: () => openEdit(s) }); b.setAttribute('aria-label', `Sticker ${i + 1}: ${s.look === 'plain' ? 'no words' : s.text}. Change it`); const li = el('li', { className: 'stk' }, b); if (s.move !== 'none') li.append(el('span', { className: 'tag', textContent: 'Moves' })); return { s, b, li }; });
  const fresh = items.filter(x => !x.s.img); if (!fresh.length || n > 0) $('#grid').replaceChildren(...items.map(x => x.li));
  for (const x of items) { if (me !== turn) return; if (!x.s.img) { x.s.img = render(x.s); await new Promise(r => setTimeout(r)); } x.b.replaceChildren(x.s.img); }
  $('#share').hidden = !(navigator.canShare && navigator.canShare({ files: [new File([new Uint8Array(4)], 'a.webp', { type: 'image/webp' })] }));
}

// ---- change one sticker
let cur, anim;
const press = (box, v) => box.querySelectorAll('[data-v]').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === v));
function openEdit(s) { cur = s; S.touched = true; $('#txt').value = s.text; syncEdit(); $('#edit').showModal(); }
function syncEdit() {
  const p = S.photos.find(q => q.id === cur.photo); cur.img = render(cur); clearInterval(anim); const c = el('canvas', { width: 512, height: 512 }), g = c.getContext('2d'); g.drawImage(cur.img, 0, 0); $('#stage').replaceChildren(c);
  if (cur.move !== 'none') { const M = MOVES[cur.move], fr = Array.from({ length: M.n }, (_, i) => render(cur, M.at(i / M.n))); let i = 0; anim = setInterval(() => { g.clearRect(0, 0, 512, 512); g.drawImage(fr[i++ % fr.length], 0, 0); }, M.ms); }
  press($('#look'), cur.look); press($('#part'), cur.part); press($('#move'), cur.move); press($('#inks'), cur.ink); $('#partBox').hidden = !headOK(p.cut); $('#txtBox').style.display = $('#inkBox').style.display = cur.look === 'plain' ? 'none' : '';
}
const group = (id, key) => $(id).addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (!b) return; cur[key] = b.dataset.v; syncEdit(); });
$('#inks').append(...inks.map(k => { const b = el('button', { type: 'button', className: 'ink' }); b.dataset.v = k; b.style.background = k === 'sun' ? INKS[k][1] : INKS[k][0]; b.setAttribute('aria-label', { hibiscus: 'Red', kopi: 'Brown', sky: 'Blue', leaf: 'Green', sun: 'Yellow', night: 'White' }[k]); return b; }));
$('#move').append(...[['none', 'Still'], ...Object.entries(MOVES).map(([k, m]) => [k, m.en])].map(([v, t]) => { const b = el('button', { type: 'button', textContent: t }); b.dataset.v = v; return b; }));
group('#look', 'look'); group('#part', 'part'); group('#inks', 'ink'); group('#move', 'move');
$('#ideas').append(...CAPTIONS.flatMap(c => c.en === c.ms ? [c.en] : [c.en, c.ms]).map(t => el('button', { type: 'button', textContent: t, onclick: () => { cur.text = $('#txt').value = t; syncEdit(); } })));
let typing; $('#txt').addEventListener('input', e => { cur.text = e.target.value; clearTimeout(typing); typing = setTimeout(syncEdit, 160); });
$('#done').onclick = () => $('#edit').close(); $('#edit').addEventListener('close', () => { clearInterval(anim); showSheet(); });
$('#del').onclick = () => { S.stickers = S.stickers.filter(s => s !== cur); $('#edit').close(); };
$('#saveOne').onclick = async () => { const f = await fileOf(cur, 0); saveFile(new Blob([f.data], { type: 'image/webp' }), f.name); };

// ---- fix the edges by hand
let F; const fc = $('#fc'), fg = fc.getContext('2d');
$('#fix').onclick = () => { const p = S.photos.find(q => q.id === cur.photo), R = p.cut.size, base = el('canvas', { width: R, height: R }), g = base.getContext('2d'), w = p.cut.win, k = R / w.side; g.fillStyle = '#888'; g.fillRect(0, 0, R, R); g.drawImage(p.photo, -w.x * k, -w.y * k, p.photo.width * k, p.photo.height * k); F = { p, R, base, a: p.cut.alpha, past: [], mode: 'add' }; fc.width = fc.height = R; $('#fixer').showModal(); paint(); };
function paint() { const { R, base, a } = F; fg.globalAlpha = 1; fg.drawImage(base, 0, 0); const im = fg.getImageData(0, 0, R, R), d = im.data; for (let i = 0; i < a.length; i++) { const v = 1 - a[i]; if (v > .01) { const j = i * 4; d[j] = d[j] * (1 - .62 * v) + 216 * .62 * v; d[j + 1] = d[j + 1] * (1 - .62 * v) + 30 * .62 * v; d[j + 2] = d[j + 2] * (1 - .62 * v) + 74 * .62 * v; } } fg.putImageData(im, 0, 0); }
function dab(e) { const r = fc.getBoundingClientRect(), s = Math.min(r.width, r.height), x = (e.clientX - r.left - (r.width - s) / 2) / s * F.R, y = (e.clientY - r.top - (r.height - s) / 2) / s * F.R, q = +$('#bs').value * F.R / 640, on = F.mode === 'add' ? 1 : 0, from = F.last || { x, y }, n = Math.max(1, Math.ceil(Math.hypot(x - from.x, y - from.y) / (q / 3)));
  for (let t = 1; t <= n; t++) { const cx = from.x + (x - from.x) * t / n, cy = from.y + (y - from.y) * t / n; for (let j = Math.max(0, cy - q | 0); j < Math.min(F.R, cy + q + 1); j++) for (let i = Math.max(0, cx - q | 0); i < Math.min(F.R, cx + q + 1); i++) { const v = Math.max(0, Math.min(1, (q - Math.hypot(i - cx, j - cy)) / 2)); if (v) { const o = j * F.R + i; F.a[o] = on ? Math.max(F.a[o], v) : Math.min(F.a[o], 1 - v); } } } F.last = { x, y }; paint(); }
fc.addEventListener('pointerdown', e => { fc.setPointerCapture(e.pointerId); F.past.push(F.a.slice()); if (F.past.length > 12) F.past.shift(); F.last = null; F.down = true; dab(e); }); fc.addEventListener('pointermove', e => F?.down && dab(e)); for (const t of ['pointerup', 'pointercancel']) fc.addEventListener(t, () => { if (F) F.down = false; });
$('#brush').onclick = e => { const b = e.target.closest('[data-v]'); if (b) { F.mode = b.dataset.v; press($('#brush'), F.mode); } }; $('#undo').onclick = () => { const a = F.past.pop(); if (a) { F.a.set(a); paint(); } }; $('#fixok').onclick = () => $('#fixer').close();
$('#fixer').addEventListener('close', () => { const p = F.p; p.edits = (p.edits || 0) + 1; if (p.look) { p.look = false; p.why = 'Edges fixed by you'; showPhotos(); } for (const s of S.stickers) if (s.photo === p.id) s.img = null; syncEdit(); });

// ---- files out
export async function fileOf(s, i) { const M = MOVES[s.move], data = M ? await moving(Array.from({ length: M.n }, (_, k) => ({ img: pixels(render(s, M.at(k / M.n))), ms: M.ms }))) : await still(pixels(s.img ||= render(s))); return { name: `${String(i + 1).padStart(2, '0')}-${slug(s.look === 'plain' ? 'sticker' : s.text)}.webp`, data, moves: !!M, words: s.look === 'plain' ? '' : s.text }; }
async function busy(b, words, f) { const t = b.textContent; b.disabled = true; b.textContent = words; try { return await f(); } catch (e) { console.error(e); oops(e.say ? e.message : 'That did not work. Please try again.'); scrollTo({ top: 0 }); } finally { b.disabled = false; b.textContent = t; } }
export async function allFiles() { const out = []; for (let i = 0; i < S.stickers.length; i++) out.push(await fileOf(S.stickers[i], i)); return out; }
const HOW = `How to use these stickers\n\nTelegram: open the chat with @Stickers, send /newpack, then send each .webp file as a file.\nWhatsApp: save a sticker to your phone. In a chat, open the sticker tab, tap the button that makes a new sticker, and choose the saved one.\n\nMade with Stick With Me.\n`;
$('#save').onclick = e => busy(e.target, 'Packing…', async () => { const fs = await allFiles(), png = await new Promise(r => tray(S.stickers[0].img).toBlob(r, 'image/png')); saveFile(zip([...fs, { name: 'tray.png', data: new Uint8Array(await png.arrayBuffer()) }, { name: 'how-to-use.txt', data: HOW }]), `${slug($('#pet').value || 'pet')}-stickers.zip`); });
$('#share').onclick = e => busy(e.target, 'Opening…', async () => { const fs = (await allFiles()).map(f => new File([f.data], f.name, { type: 'image/webp' })); try { await navigator.share({ files: fs }); } catch (x) { if (x.name !== 'AbortError') throw x; } });
$('#publish').onclick = e => busy(e.target, 'Making the page…', async () => {
  const pet = $('#pet').value.trim(), res = $('#res').value.trim(); if (!pet) { $('#pet').focus(); return oops("Add the pet's name first."); } oops('');
  const fs = await allFiles(), id = await publish({ pet, rescuer: res, stickers: fs.map((f, i) => ({ name: f.name, slug: f.words ? slug(f.words) : 'sticker', words: f.words, moves: f.moves, data: f.data })) }); location.href = `pack.html#${id}`;
});

// ---- page wiring
$('#files').addEventListener('change', e => { addFiles(e.target.files); e.target.value = ''; }); $('#pickbtn').onclick = e => { e.preventDefault(); $('#files').click(); }; $('#more').onclick = () => $('#files').click();
for (const t of ['dragover', 'dragenter']) addEventListener(t, e => { e.preventDefault(); $('#drop').classList.add('over'); }); addEventListener('dragleave', e => { if (!e.relatedTarget) $('#drop').classList.remove('over'); }); addEventListener('drop', e => { e.preventDefault(); $('#drop').classList.remove('over'); if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files); });
addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])]; if (f.length) addFiles(f); });
$('#lang').onclick = e => { const b = e.target.closest('[data-l]'); if (!b) return; S.lang = b.dataset.l; $('#lang').querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); S.stickers.forEach((s, i) => { const c = CAPTIONS.find(c => c.id === s.cap); if (c && (s.text === c.en || s.text === c.ms)) { s.text = say(s.cap, langAt(i)); s.img = null; } }); showSheet(); };
fetch('samples/list.json').then(r => r.ok ? r.json() : []).then(l => { $('#sample').hidden = $('#credit').hidden = !l.length; $('#sample').onclick = async () => addFiles(await Promise.all(l.map(async n => new File([await (await fetch('samples/' + n)).blob()], n, { type: 'image/jpeg' })))); }).catch(() => { $('#sample').hidden = true; });
online().then(y => { $('#online').textContent = y ? 'The pack page goes online for anyone with the link. Only the finished stickers are sent, never your photos.' : 'The pack page stays on this device.'; });
ask(null).catch(() => {}); // get the network ready while the person picks photos

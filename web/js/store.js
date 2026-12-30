// Where packs live. With the small PHP server (web/api) they are shared, so a pack made on one phone opens on another.
// Without it, everything still works on this device only.
import { split, DAY } from './money.js';
const API = 'api/index.php?do=', J = { 'content-type': 'application/json' };
let up; export const online = () => up ??= fetch(API + 'hello').then(r => r.json()).then(j => j.ok === true).catch(() => false);
async function call(what, body) { let r, j; try { r = await fetch(API + what, body ? { method: 'POST', headers: J, body: JSON.stringify(body) } : { cache: 'no-store' }); j = await r.json(); } catch { throw Object.assign(new Error('No connection. Check your internet and try again.'), { say: true }); } if (!r.ok) throw Object.assign(new Error(j.error || 'Please try again.'), { say: true, code: r.status }); return j; }

const open = () => new Promise((ok, no) => { const q = indexedDB.open('stick-with-me', 1); q.onupgradeneeded = () => q.result.createObjectStore('packs', { keyPath: 'id' }); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); });
const tx = async (mode, f) => { const db = await open(); return new Promise((ok, no) => { const t = db.transaction('packs', mode), r = f(t.objectStore('packs')); t.oncomplete = () => { db.close(); ok(r?.result); }; t.onerror = t.onabort = () => { db.close(); no(t.error); }; }); };
const keep = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { } }, read = k => { try { return JSON.parse(localStorage.getItem(k)) || {}; } catch { return {}; } };
const FREE = 3, urls = new WeakMap(), src = f => { if (!urls.has(f)) urls.set(f, URL.createObjectURL(f)); return urls.get(f); };
const gift = id => read('swm-gifts')[id], local = p => ({ ...p, paid: gift(p.id), stickers: p.stickers.map((s, i) => ({ ...s, open: !!gift(p.id) || i < FREE, url: src(s.file) })) });
let ex; const examples = () => ex ??= fetch('packs/list.json').then(r => r.ok ? r.json() : []).catch(() => []), shown = p => ({ ...p, example: true, paid: gift(p.id), stickers: p.stickers.map((s, i) => ({ ...s, open: !!gift(p.id) || i < FREE, url: 'packs/' + s.url })) });

/** p = {pet, rescuer, stickers: [{name, slug, words, moves, data: Uint8Array}]}. Gives back the pack's id. */
export async function publish(p) {
  if (await online()) { const b64 = async d => (await new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(new Blob([d])); })).split(',')[1], r = await call('make', { pet: p.pet, rescuer: p.rescuer, stickers: await Promise.all(p.stickers.map(async s => ({ slug: s.slug, words: s.words, moves: s.moves, data: await b64(s.data) }))) }); keep('swm-mine', { ...read('swm-mine'), [r.id]: r.owner }); return r.id; }
  const id = slug(p.pet) + '-' + Date.now().toString(36); await tx('readwrite', s => s.put({ id, pet: p.pet, rescuer: p.rescuer, at: Date.now(), stickers: p.stickers.map(s => ({ name: s.name, words: s.words, moves: s.moves, file: new Blob([s.data], { type: 'image/webp' }) })) })); return id;
}
export async function getPack(id) {
  const e = (await examples()).find(p => p.id === id); if (e) return shown(e); const own = await tx('readonly', s => s.get(id)).catch(() => null); if (own) return local(own);
  if (!await online()) return null; const g = gift(id); try { const p = await call(`pack&id=${encodeURIComponent(id)}${g?.g ? `&g=${g.g}&t=${g.t}` : ''}`); return { ...p, paid: p.paid ? g : null, shared: true, mine: !!read('swm-mine')[id] }; } catch (x) { if (x.code === 404) return null; throw x; }
}
export async function allPacks() { const L = (await tx('readonly', s => s.getAll()).catch(() => [])).map(local), S = await online() ? (await call('list')).packs.map(p => ({ ...p, shared: true })) : []; return [...S, ...L].sort((a, b) => b.at - a.at).concat((await examples()).map(shown)); }
/** A test gift. On the server it goes through the same three steps a real payment would. */
export async function give(p, rm, way) {
  let g; if (p.shared) { const o = await call(`give&id=${p.id}`, { rm, way }), bank = await call('testpay', { gift: o.gift }), done = await call('paid', bank); if (!done.paid) throw new Error('The test payment did not go through.'); g = { ...o.split, g: o.gift, t: o.token, ref: 'TEST-' + o.gift.toUpperCase() }; }
  else { const d = new Date().toDateString(), t = read('swm-pay'), n = t.d === d ? t.n : 0; if (n >= DAY) throw Object.assign(new Error(`This device already made ${DAY} test payments today. Please come back tomorrow.`), { say: true }); keep('swm-pay', { d, n: n + 1 }); await new Promise(r => setTimeout(r, 700)); g = { ...split(rm, way), ref: 'TEST-' + Math.random().toString(36).slice(2, 10).toUpperCase() }; }
  keep('swm-gifts', { ...read('swm-gifts'), [p.id]: { ...g, way, at: Date.now() } }); return getPack(p.id);
}
export const report = p => call(`report&id=${p.id}`, {}), remove = async p => { if (p.shared) await call(`remove&id=${p.id}`, { owner: read('swm-mine')[p.id] }); else await tx('readwrite', s => s.delete(p.id)); };
export function saveFile(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 30000); }
export const slug = s => (s || 'pack').normalize('NFKD').replace(/[^\w]+/g, '-').replace(/^-+|-+$/g, '').toLowerCase().slice(0, 30) || 'pack';

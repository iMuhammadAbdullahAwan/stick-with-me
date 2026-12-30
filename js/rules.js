// Turns the checker's numbers into a plain decision for each photo. Limits come from models/limits.json (set in the notebook).
import { bitsApart } from './vision.js';
export const LIMITS = { pet: .5, good: .55, poor: .2, sharp: .012, same: 26, cut: .3 };
export function judge(p, L) {
  const c = p.cut; if (!c.found || c.facts.pet < L.pet) return { ok: false, why: 'No cat or dog found' };
  if (c.sharp < L.sharp) return { ok: false, why: 'Too blurry' };
  if (c.quality !== null && c.quality < L.poor) return { ok: false, why: 'Cut-out is not clean' };
  if (c.quality !== null && c.quality < L.good) return { ok: true, look: true, why: 'Check the edges' };
  if (c.facts.touch > L.cut) return { ok: true, why: 'Used, pet is cut by the photo edge' };
  return { ok: true, why: 'Good' };
}
export const points = p => p.cut.found ? (p.cut.quality ?? .7) * 2 + Math.min(1, p.cut.sharp / .06) * .6 - p.cut.facts.touch * .8 + (p.like ?? 0) : -9;
/** Mark every photo, drop near copies, best first. */
export function sortPhotos(photos, L = LIMITS) {
  for (const p of photos) if (p.cut && !p.forced) Object.assign(p, { twin: null, best: false, look: false }, judge(p, L)); else if (p.forced) Object.assign(p, { ok: true, look: true, why: 'Used, check the edges' });
  const good = photos.filter(p => p.cut && p.ok).sort((a, b) => points(b) - points(a)), kept = [];
  for (const p of good) { const t = !p.forced && kept.find(k => bitsApart(k.cut.print, p.cut.print) <= L.same); if (t) Object.assign(p, { ok: false, twin: t.id, why: 'Almost the same as another photo' }); else kept.push(p); }
  if (kept[0]) kept[0].best = true; return kept;
}

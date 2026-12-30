// A vote with no server. Picks are packed into a short code that the friend sends back by chat.
const AL = '0123456789ABCDEFGHJKMNPQRSTVWXYZ', v = document.querySelector('#v'), el = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
export function code(who, picks) { const body = picks.map(([p, left]) => { const q = p * 2 + (left ? 1 : 0); return AL[q >> 5] + AL[q & 31]; }).join(''); let c = 7; for (const ch of who + body) c = (c * 31 + AL.indexOf(ch)) % 1024; return `SWM1.${who}.${body}.${AL[c >> 5]}${AL[c & 31]}`; }
const mix = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
const EACH = 24, AGAIN = 3;
const keep = { get: () => { try { return JSON.parse(localStorage.getItem('swm-vote')); } catch { return null; } }, set: o => { try { localStorage.setItem('swm-vote', JSON.stringify(o)); } catch { /* private window: the vote still works */ } } };
async function start() {
  const d = await fetch('vote/pairs.json').then(r => r.ok ? r.json() : null).catch(() => null);
  if (!d?.pairs?.length) return v.replaceChildren(el('h1', { textContent: 'The vote is not open yet' }), el('p', { textContent: 'Please try the link again later.' }));
  const saved = keep.get(), mine = saved?.set === d.set ? saved : null; if (mine?.done) return finish(mine.code);
  const skip = new Set(d.skip || []), all = [...d.pairs.keys()].filter(k => !skip.has(k)); // skipped pairs keep their numbers, so old codes stay right
  let base = mix(all).slice(0, EACH), order = [...base, ...mix(base.slice(0, Math.max(0, base.length - 6))).slice(0, AGAIN)], who = Array.from(crypto.getRandomValues(new Uint8Array(4)), x => AL[x & 31]).join(''), picks = [], side = order.map(() => Math.random() < .5); order.slice(base.length).forEach((p, i) => { side[base.length + i] = !side[base.indexOf(p)]; });
  if (mine?.order) ({ order, who, picks, side } = mine); // go on where this friend stopped
  const imgs = new Map(), load = full => { const n = full.split('#')[0]; // 'sheet.webp#5' is the sixth 320 px square of a sheet with 8 in a row
    if (!imgs.has(n)) imgs.set(n, new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = 'vote/' + n; })); return imgs.get(n); };
  const bar = el('i'), prog = el('div', { className: 'prog', role: 'progressbar', ariaLabel: 'Progress' }, bar), h = el('h1', { textContent: 'Which one would you send to a friend?' }), two = el('div', { className: 'two' }), foot = el('p', { className: 'fine', textContent: d.credit || '' }), back = el('button', { className: 'btn small bare', type: 'button', textContent: 'Go back one', style: 'justify-self:start' });
  v.replaceChildren(h, el('p', { textContent: `Tap the sticker you like more. ${order.length} quick picks, about two minutes.` }), prog, two, back, foot); let lock = false;
  back.onclick = () => { if (picks.length && !lock) { picks.pop(); ask(); } };
  async function ask() {
    const i = picks.length; if (i) keep.set({ set: d.set, who, order, side, picks }); bar.style.width = i / order.length * 100 + '%'; prog.ariaValueNow = Math.round(i / order.length * 100); back.style.visibility = i ? 'visible' : 'hidden'; if (i === order.length) { const c = code(who, picks); keep.set({ done: true, set: d.set, code: c }); return finish(c); }
    const [a, b] = d.pairs[order[i]], flip = side[i], names = flip ? [b, a] : [a, b], spot = n => { const k = n.split('#')[1]; return k === undefined ? null : [k % 8 * 320, (k >> 3) * 320, 320, 320]; }; if (order[i + 1] !== undefined) d.pairs[order[i + 1]].forEach(load);
    let pics; try { pics = await Promise.all(names.map(load)); } catch { return v.replaceChildren(el('h1', { textContent: 'A sticker did not load' }), el('p', { textContent: 'Check your internet, then reload the page.' })); }
    lock = false; two.replaceChildren(...pics.map((im, k) => { const c = el('canvas', { width: 320, height: 320 }); c.getContext('2d').drawImage(im, ...(spot(names[k]) || []), 0, 0, 320, 320); const btn = el('button', { type: 'button', ariaLabel: k ? 'Right sticker' : 'Left sticker' }, c); btn.onclick = () => { if (lock) return; lock = true; btn.classList.add('hit'); picks.push([order[i], (k === 0) !== flip]); setTimeout(ask, 180); }; return btn; }));
  }
  two.oncontextmenu = e => e.preventDefault(); // these photos may be looked at here, not saved
  addEventListener('keydown', e => { const k = { ArrowLeft: 0, ArrowRight: 1 }[e.key]; if (k !== undefined && two.isConnected) two.children[k]?.click(); }); ask();
}
function finish(c) {
  const again = el('button', { className: 'btn small bare', type: 'button', textContent: 'Another person wants to vote on this phone', style: 'justify-self:start' }); let sure = false; // the code goes away, so ask first
  again.onclick = () => { if (!sure) { sure = true; again.textContent = 'Did you send the code? Press again to start a new vote'; return; } keep.set(null); start(); };
  const ok = el('p', { className: 'fine', role: 'status' }), text = `My sticker votes: ${c}`;
  v.replaceChildren(el('h1', { textContent: 'Done, thank you!' }), el('p', { textContent: 'One last step. Send this code back to the friend who gave you the link. It holds only your picks, no name.' }), el('div', { className: 'code', textContent: c }), el('div', { style: 'display:flex;gap:10px;flex-wrap:wrap' }, el('button', { className: 'btn go', type: 'button', textContent: 'Copy the code', onclick: async () => { try { await navigator.clipboard.writeText(text); ok.textContent = 'Copied. Now paste it in your chat.'; } catch { ok.textContent = 'Press and hold the code to copy it.'; } } }), ...(navigator.share && self === top ? [el('button', { className: 'btn', type: 'button', textContent: 'Send it', onclick: () => navigator.share({ text }).catch(() => {}) })] : [])), ok, again);
}
if (v) start();

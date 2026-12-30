// Draws one sticker on a 512×512 canvas: pet, white edge, words. Uses the head position to place words and to make face stickers.
import { distance, box } from './vision.js';
export const SIZE = 512, MARGIN = 14, EDGE = 11;
export const INKS = { hibiscus: ['#d81e4a', '#ffffff'], kopi: ['#4a2413', '#ffffff'], sky: ['#0b63ce', '#ffffff'], leaf: ['#0a7a4b', '#ffffff'], sun: ['#17302b', '#ffc531'], night: ['#ffffff', '#17302b'] };
const mk = (w, h = w) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const rd = c => c.getContext('2d', { willReadFrequently: true });

/** The pet alone, transparent around it. photo = canvas, cut = result of cutPet. part: 'body' | 'face' */
export function petLayer(photo, cut, part = 'body') {
  const R = cut.size, c = mk(R), g = rd(c), { x, y, side } = cut.win, k = R / side;
  g.imageSmoothingQuality = 'high'; g.drawImage(photo, -x * k, -y * k, photo.width * k, photo.height * k);
  const im = g.getImageData(0, 0, R, R), a = cut.alpha, face = part === 'face' && headOK(cut); let hx, hy, rx, ry;
  if (face) { const h = cut.head; hx = (h.x + h.w / 2 - x) * k; hy = (h.y + h.h * .5 - y) * k; rx = h.w * .5 * k * 1.22; ry = h.h * .5 * k * 1.2; }
  for (let i = 0, p = 3; i < R * R; i++, p += 4) {
    let v = a[i];
    if (face && v) { const dx = (i % R - hx) / rx, dy = ((i / R | 0) - hy) / ry, e = dy < 0 ? 1.32 : 1, d = Math.pow(Math.abs(dx) ** 2.8 + Math.abs(dy / e) ** 2.8, 1 / 2.8); v *= Math.max(0, Math.min(1, (1.03 - d) * ry / 2.5)); }
    im.data[p] = Math.round(im.data[p] / 255 * v * 255);
  }
  g.putImageData(im, 0, 0); return c;
}
export const headOK = cut => !!cut.head && cut.head.w > 0 && cut.head.w * cut.head.h > .012 * cut.win.side ** 2 && cut.head.w < cut.win.side;

function fit(g, text, max, big, small) { // biggest size that fits on one line, else two balanced lines
  const w = (s, t) => { g.font = `800 ${s}px "Baloo 2", system-ui, sans-serif`; return g.measureText(t).width; };
  for (let s = big; s >= small; s -= 2) if (w(s, text) <= max) return { s, lines: [text] };
  const words = text.split(' '); let best = null;
  for (let s = big; s >= 24; s -= 2) { for (let i = 1; i < words.length; i++) { const L = [words.slice(0, i).join(' '), words.slice(i).join(' ')], m = Math.max(w(s, L[0]), w(s, L[1])); if (m <= max && (!best || m < best.m)) best = { s, lines: L, m }; } if (best) return best; if (words.length < 2 && w(s, text) <= max) return { s, lines: [text] }; }
  return { s: 24, lines: [text.slice(0, 24)] };
}
function rounded(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

/** look: 'plain' | 'words' | 'bubble'. pose moves the pet for animated stickers. */
export function draw({ pet, cut, look = 'words', text = '', ink = 'hibiscus', part = 'body', tilt = -3, pose = null }) {
  const R = pet.width, im = rd(pet).getImageData(0, 0, R, R).data, m = new Float32Array(R * R); for (let i = 0; i < m.length; i++) m[i] = im[i * 4 + 3] / 255;
  const b = box(m, R, R, .3), out = mk(SIZE); if (!b) return out;
  const g = rd(out), art = mk(SIZE), a = rd(art), words = mk(SIZE), t = rd(words), room = SIZE - 2 * (MARGIN + EDGE), pw = b.x1 - b.x0, ph = b.y1 - b.y0;
  const hasText = look !== 'plain' && text.trim(), T = hasText ? fit(t, text.trim(), room - (look === 'bubble' ? 56 : 16), look === 'bubble' ? 58 : 92, look === 'bubble' ? 40 : 54) : null, lh = T ? T.s * .92 : 0, th = T ? lh * T.lines.length : 0;
  const hk = cut.size / cut.win.side, head = cut.head && { x: (cut.head.x - cut.win.x) * hk, y: (cut.head.y - cut.win.y) * hk, w: cut.head.w * hk, h: cut.head.h * hk };
  const headMid = head ? (head.y + head.h / 2 - b.y0) / ph : .3, up = look === 'bubble' ? true : part === 'face' ? false : headMid > .62; // words go to the side away from the face
  const lap = look === 'bubble' ? 0 : Math.min(.45 * th, part === 'face' ? .2 * th : .45 * th), free = room - (T ? th - lap + (look === 'bubble' ? 40 : 0) : 0), k = Math.min(room / pw, free / ph), w = pw * k, h = ph * k;
  let px = (SIZE - w) / 2, py = up ? SIZE - MARGIN - EDGE - h : MARGIN + EDGE; if (!T) py = (SIZE - h) / 2;
  const total = h + (T ? th - lap + (look === 'bubble' ? 40 : 0) : 0), slack = (room - total) / 2; if (T) py += up ? -slack : slack;
  a.imageSmoothingQuality = 'high'; const P = pose || { x: 0, y: 0, r: 0, sx: 1, sy: 1 }; a.save(); a.translate(px + w / 2 + P.x, py + h + P.y); a.rotate(P.r); a.scale(P.sx, P.sy); a.drawImage(pet, b.x0, b.y0, pw, ph, -w / 2, -h, w, h); a.restore();
  const [fill, halo] = INKS[ink] || INKS.hibiscus;
  if (T && look === 'words') {
    const cy = up ? py - th + lap + th / 2 : py + h - lap + th / 2; t.translate(SIZE / 2, Math.min(SIZE - MARGIN - th / 2, Math.max(MARGIN + th / 2, cy))); t.rotate(tilt * Math.PI / 180);
    t.font = `800 ${T.s}px "Baloo 2", system-ui, sans-serif`; t.textAlign = 'center'; t.textBaseline = 'middle'; t.lineJoin = 'round';
    T.lines.forEach((l, i) => { const y = (i - (T.lines.length - 1) / 2) * lh + T.s * .06; t.lineWidth = T.s * .2; t.strokeStyle = halo; t.strokeText(l, 0, y); }); T.lines.forEach((l, i) => { t.fillStyle = fill; t.fillText(l, 0, (i - (T.lines.length - 1) / 2) * lh + T.s * .06); });
  }
  if (T && look === 'bubble') {
    t.font = `800 ${T.s}px "Baloo 2", system-ui, sans-serif`; const tw = Math.max(...T.lines.map(l => t.measureText(l).width)), bw = tw + 48, bh = th + 24, hx = head ? px + (head.x + head.w / 2 - b.x0) * k : SIZE / 2, hy = head ? py + Math.max(0, (head.y - b.y0) * k) : py;
    let bx = Math.max(MARGIN + EDGE, Math.min(SIZE - MARGIN - EDGE - bw, hx < SIZE / 2 ? hx - bw * .3 : hx - bw * .7)), by = Math.max(MARGIN + EDGE, py - bh - 16); const body = ink === 'night' ? '#17302b' : fill, pen = ink === 'night' ? '#ffffff' : halo;
    t.fillStyle = body; rounded(t, bx, by, bw, bh, Math.min(30, bh / 2)); t.fill(); const tx = Math.max(bx + 40, Math.min(bx + bw - 40, hx)); t.beginPath(); t.moveTo(tx - 18, by + bh - 4); t.lineTo(tx + (hx < tx ? -8 : 8), Math.min(by + bh + 34, hy + 14)); t.lineTo(tx + 18, by + bh - 4); t.closePath(); t.fill();
    t.textAlign = 'center'; t.textBaseline = 'middle'; t.fillStyle = pen; T.lines.forEach((l, i) => t.fillText(l, bx + bw / 2, by + bh / 2 + (i - (T.lines.length - 1) / 2) * lh + T.s * .06));
  }
  // the white die-cut edge hugs pet and words together
  const A = a.getImageData(0, 0, SIZE, SIZE).data, W = t.getImageData(0, 0, SIZE, SIZE).data, s = new Float32Array(SIZE * SIZE); for (let i = 0; i < s.length; i++) s[i] = Math.max(A[i * 4 + 3], W[i * 4 + 3]) / 255;
  const d = distance(s, SIZE, SIZE), E = g.createImageData(SIZE, SIZE); for (let i = 0; i < d.length; i++) { E.data[i * 4] = E.data[i * 4 + 1] = E.data[i * 4 + 2] = 255; E.data[i * 4 + 3] = Math.max(0, Math.min(1, EDGE + .5 - d[i])) * 255; }
  g.putImageData(E, 0, 0); g.drawImage(art, 0, 0); g.drawImage(words, 0, 0); return out;
}

/** Small moves made from one still photo. Each returns poses for a loop. */
export const MOVES = {
  hop: { en: 'Hop', n: 10, ms: 70, at: p => { const s = Math.abs(Math.sin(Math.PI * p)), q = Math.max(0, 1 - s * 4); return { x: 0, y: -34 * s, r: 0, sx: 1 + .05 * q, sy: 1 - .06 * q }; } },
  wiggle: { en: 'Wiggle', n: 10, ms: 70, at: p => ({ x: 0, y: 0, r: .075 * Math.sin(2 * Math.PI * p), sx: 1, sy: 1 }) },
  breathe: { en: 'Breathe', n: 10, ms: 130, at: p => { const s = .5 - .5 * Math.cos(2 * Math.PI * p); return { x: 0, y: 0, r: 0, sx: 1 + .018 * s, sy: 1 + .035 * s }; } },
  shake: { en: 'Shake', n: 6, ms: 60, at: p => ({ x: 9 * Math.sin(2 * Math.PI * p), y: 0, r: .02 * Math.sin(4 * Math.PI * p), sx: 1, sy: 1 }) },
};
export const pixels = c => rd(c).getImageData(0, 0, c.width, c.height);
export function tray(sticker) { const c = mk(96), g = rd(c); g.imageSmoothingQuality = 'high'; g.drawImage(sticker, 0, 0, 96, 96); return c; }

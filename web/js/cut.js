// The two-look cut-out. Runs the network once on the whole photo, then once more on the pet only, so fur edges get more pixels.
import { sampleWindow, look, tidy, box, facts, sharp, guided, distance, print16 } from './vision.js';
const N = 256;

export async function cutPet(run, img, check) {
  const { data, width: w, height: h } = img, side = Math.max(w, h);
  const x1 = sampleWindow(data, w, h, w / 2, h / 2, side, N), a = await run(x1);
  const k = side / N, ox = w / 2 - side / 2, oy = h / 2 - side / 2, first = Float32Array.from(a.mask); tidy(first, N, N);
  const b = box(first, N, N), kind = Array.from(a.kind); if (!b) return { found: false, kind, print: print16(data, w, h) };
  const bw = (b.x1 - b.x0) * k, bh = (b.y1 - b.y0) * k, z = Math.min(side * 1.05, Math.max(bw, bh) * 1.22 + 8), cx = ox + (b.x0 + b.x1) / 2 * k, cy = oy + (b.y0 + b.y1) / 2 * k;
  const x2 = sampleWindow(data, w, h, cx, cy, z, N), c = await run(x2), second = Float32Array.from(c.mask);
  const share = tidy(second, N, N), k2 = z / N, X = cx - z / 2, Y = cy - z / 2;
  const kd = kind.map((v, i) => (v + c.kind[i]) / 2);
  const f = facts(a.mask, c.mask, N, { x: (X - ox) / k, y: (Y - oy) / k, k: k2 / k, px0: -X / k2, py0: -Y / k2, px1: (w - X) / k2, py1: (h - Y) / k2 }, kd);
  const blur = sharp(x2, second, N) * 1; // read at the pet's own scale
  const hb = c.head, head = { x: X + (hb[0] - hb[2] / 2) * z, y: Y + (hb[1] - hb[3] / 2) * z, w: hb[2] * z, h: hb[3] * z };
  // what the photo picker reads: the same 15 facts as in the notebook, then the network's own features
  let t = 0, t2 = 0; const np = w * h; for (let i = 0; i < np * 4; i += 4) for (let j = 0; j < 3; j++) { const v = data[i + j] / 255; t += v; t2 += v * v; } const light = t / (3 * np), contrast = Math.sqrt(Math.max(0, t2 / (3 * np) - light * light));
  const reads = [f.area, f.soft, f.sure, f.agree, f.whole, f.round, f.touch, f.pet, blur, hb[2] * hb[3], hb[1], light, contrast, h / w, Math.abs(hb[0] - .5), ...(c.feat || [])];
  // full-size soft edge for the pet window
  const R = Math.max(64, Math.min(640, Math.round(z))), q = z / R, g = new Float32Array(R * R), p = new Float32Array(R * R), big = sampleWindow(data, w, h, cx, cy, z, R), n = R * R;
  for (let y = 0, i = 0; y < R; y++) for (let x = 0; x < R; x++, i++) { g[i] = .299 * big[i] + .587 * big[i + n] + .114 * big[i + 2 * n]; p[i] = look(second, N, (x + .5) * N / R - .5, (y + .5) * N / R - .5); }
  const al = guided(g, p, R, R, Math.max(3, Math.round(R / 90)), 3e-4);
  for (let y = 0, i = 0; y < R; y++) for (let x = 0; x < R; x++, i++) { // keep the net's word far from the edge, tighten the soft band, no pet outside the photo
    const px = X + (x + .5) * q, py = Y + (y + .5) * q; let v = p[i] > .97 ? 1 : p[i] < .03 ? 0 : al[i]; v = Math.max(0, Math.min(1, (v - .22) / .56)); al[i] = px < 0 || py < 0 || px > w || py > h ? 0 : v;
  }
  const far = distance(al, R, R), reach = 2 + R / 110; for (let i = 0; i < n; i++) if (far[i] > reach) al[i] = 0; // soft smears far from the pet go
  const quality = check ? score(check, f) : null;
  return { found: true, kind: kd, facts: f, blobs: share, sharp: blur, head, reads, quality, alpha: al, size: R, win: { x: X, y: Y, side: z }, print: print16(data, w, h) };
}

/** Chance that this cut-out is good. Weights are learnt in the notebook (logistic regression). */
export function score(c, f) { let z = c.bias; c.names.forEach((n, i) => { const v = Math.max(c.lo[i], Math.min(c.hi[i], f[n])); z += c.w[i] * (v - c.mean[i]) / c.sd[i]; }); return 1 / (1 + Math.exp(-z)); }

/** How much a rescuer would like to put this photo first. A weighted sum, learnt in the notebook. */
export const liking = (L, x) => L && x.length >= L.w.length ? L.w.reduce((s, w, i) => s + w * x[i], L.bias) : 0;

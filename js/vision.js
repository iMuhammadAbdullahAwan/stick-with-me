// Pure number work on pixels. No page code here, so it can be tested in Node.

/** Average-resample a square window (cx, cy, side) of an RGBA picture into out×out RGB, 0..1. Outside the picture = fill. */
export function sampleWindow(px, w, h, cx, cy, side, out, fill = [0.485, 0.456, 0.406]) {
  const dst = new Float32Array(3 * out * out), n = out * out, f = side / out, x0 = cx - side / 2, y0 = cy - side / 2;
  const sub = Math.max(1, Math.min(4, Math.ceil(f))), inv = 1 / (sub * sub);
  for (let y = 0; y < out; y++) for (let x = 0; x < out; x++) {
    let r = 0, g = 0, b = 0;
    for (let v = 0; v < sub; v++) for (let u = 0; u < sub; u++) {
      const sx = x0 + (x + (u + .5) / sub) * f - .5, sy = y0 + (y + (v + .5) / sub) * f - .5;
      if (sx < -.5 || sy < -.5 || sx > w - .5 || sy > h - .5) { r += fill[0] * 255; g += fill[1] * 255; b += fill[2] * 255; continue; }
      const ax = Math.max(0, Math.min(w - 1, sx)), ay = Math.max(0, Math.min(h - 1, sy)), ix = Math.min(w - 2, ax | 0) || 0, iy = Math.min(h - 2, ay | 0) || 0;
      const ux = ax - ix, uy = ay - iy, a = (iy * w + ix) * 4, bR = w > 1 ? 4 : 0, bD = h > 1 ? w * 4 : 0;
      const c0 = (1 - ux) * (1 - uy), c1 = ux * (1 - uy), c2 = (1 - ux) * uy, c3 = ux * uy;
      r += px[a] * c0 + px[a + bR] * c1 + px[a + bD] * c2 + px[a + bR + bD] * c3;
      g += px[a + 1] * c0 + px[a + bR + 1] * c1 + px[a + bD + 1] * c2 + px[a + bR + bD + 1] * c3;
      b += px[a + 2] * c0 + px[a + bR + 2] * c1 + px[a + bD + 2] * c2 + px[a + bR + bD + 2] * c3;
    }
    const i = y * out + x; dst[i] = r * inv / 255; dst[i + n] = g * inv / 255; dst[i + 2 * n] = b * inv / 255;
  }
  return dst;
}

/** Bilinear lookup in a one-channel n×n map. */
export function look(m, n, x, y) {
  x = Math.max(0, Math.min(n - 1, x)); y = Math.max(0, Math.min(n - 1, y));
  const i = Math.min(n - 2, x | 0), j = Math.min(n - 2, y | 0), u = x - i, v = y - j, a = j * n + i;
  return (m[a] * (1 - u) + m[a + 1] * u) * (1 - v) + (m[a + n] * (1 - u) + m[a + n + 1] * u) * v;
}

/** Label 4-connected blobs where m > t. Returns labels and sizes (index 0 = outside). */
export function blobs(m, w, h, t = .5) {
  const lab = new Int32Array(w * h), size = [0], st = new Int32Array(w * h);
  for (let s = 0; s < w * h; s++) {
    if (lab[s] || !(m[s] > t)) continue;
    const id = size.length; let c = 0, top = 0; st[top++] = s; lab[s] = id;
    while (top) {
      const i = st[--top], x = i % w; c++;
      if (x > 0 && !lab[i - 1] && m[i - 1] > t) { lab[i - 1] = id; st[top++] = i - 1; }
      if (x < w - 1 && !lab[i + 1] && m[i + 1] > t) { lab[i + 1] = id; st[top++] = i + 1; }
      if (i >= w && !lab[i - w] && m[i - w] > t) { lab[i - w] = id; st[top++] = i - w; }
      if (i < w * (h - 1) && !lab[i + w] && m[i + w] > t) { lab[i + w] = id; st[top++] = i + w; }
    }
    size.push(c);
  }
  return { lab, size };
}

/** Drop crumbs (blobs much smaller than the biggest) and fill small holes. Changes m in place; returns share of the biggest blob. */
export function tidy(m, w, h, keep = .2, hole = .006) {
  const { lab, size } = blobs(m, w, h); let best = 0, tot = 0;
  for (let i = 1; i < size.length; i++) { tot += size[i]; if (size[i] > size[best] || !best) best = i; }
  if (!best) return 0;
  for (let i = 0; i < m.length; i++) if (lab[i] && size[lab[i]] < keep * size[best]) m[i] = Math.min(m[i], .05);
  // soft pixels that belong to no kept blob
  const near = blobs(m, w, h, .1), has = new Uint8Array(near.size.length);
  for (let i = 0; i < m.length; i++) if (m[i] > .5) has[near.lab[i]] = 1;
  for (let i = 0; i < m.length; i++) if (near.lab[i] && !has[near.lab[i]]) m[i] = 0;
  const neg = new Float32Array(m.length); for (let i = 0; i < m.length; i++) neg[i] = 1 - m[i];
  const H = blobs(neg, w, h), edge = new Uint8Array(H.size.length);
  for (let x = 0; x < w; x++) { edge[H.lab[x]] = 1; edge[H.lab[(h - 1) * w + x]] = 1; }
  for (let y = 0; y < h; y++) { edge[H.lab[y * w]] = 1; edge[H.lab[y * w + w - 1]] = 1; }
  for (let i = 0; i < m.length; i++) if (H.lab[i] && !edge[H.lab[i]] && H.size[H.lab[i]] < hole * w * h) m[i] = 1;
  return size[best] / tot;
}

export function box(m, w, h, t = .5) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) if (m[i] > t) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return x1 < 0 ? null : { x0, y0, x1: x1 + 1, y1: y1 + 1 };
}

function blur1(src, w, h, r) { // box mean, running sums, edges handled
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let s = 0, n = 0; for (let x = -r; x < w; x++) { if (x + r < w) { s += src[y * w + x + r]; n++; } if (x - r - 1 >= 0) { s -= src[y * w + x - r - 1]; n--; } if (x >= 0) t[y * w + x] = s / n; } }
  for (let x = 0; x < w; x++) { let s = 0, n = 0; for (let y = -r; y < h; y++) { if (y + r < h) { s += t[(y + r) * w + x]; n++; } if (y - r - 1 >= 0) { s -= t[(y - r - 1) * w + x]; n--; } if (y >= 0) o[y * w + x] = s / n; } }
  return o;
}

/** Guided filter (He et al.): pulls a soft mask onto the real edges of the photo. g = grey photo 0..1. */
export function guided(g, p, w, h, r = 6, eps = 2e-4) {
  const n = w * h, gg = new Float32Array(n), gp = new Float32Array(n);
  for (let i = 0; i < n; i++) { gg[i] = g[i] * g[i]; gp[i] = g[i] * p[i]; }
  const mg = blur1(g, w, h, r), mp = blur1(p, w, h, r), cgg = blur1(gg, w, h, r), cgp = blur1(gp, w, h, r), a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { a[i] = (cgp[i] - mg[i] * mp[i]) / (cgg[i] - mg[i] * mg[i] + eps); b[i] = mp[i] - a[i] * mg[i]; }
  const ma = blur1(a, w, h, r), mb = blur1(b, w, h, r), o = new Float32Array(n);
  for (let i = 0; i < n; i++) o[i] = Math.max(0, Math.min(1, ma[i] * g[i] + mb[i]));
  return o;
}

/** Exact distance (in pixels) from every pixel to the nearest pixel where m > .5 (Felzenszwalb & Huttenlocher). */
export function distance(m, w, h) {
  const INF = 1e12, d = new Float64Array(w * h), N = Math.max(w, h), f = new Float64Array(N), v = new Int32Array(N), z = new Float64Array(N + 1);
  for (let i = 0; i < w * h; i++) d[i] = m[i] > .5 ? 0 : INF;
  const line = (n, get, set) => {
    for (let q = 0; q < n; q++) f[q] = get(q); let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < n; q++) { let s; do { s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); } while (s <= z[k] && --k > -1); k++; v[k] = q; z[k] = s; z[k + 1] = INF; }
    k = 0; for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; set(q, (q - v[k]) ** 2 + f[v[k]]); }
  };
  for (let x = 0; x < w; x++) line(h, q => d[q * w + x], (q, val) => { d[q * w + x] = val; });
  for (let y = 0; y < h; y++) line(w, q => d[y * w + q], (q, val) => { d[y * w + q] = val; });
  const o = new Float32Array(w * h); for (let i = 0; i < o.length; i++) o[i] = Math.sqrt(Math.min(d[i], 1e9)); return o;
}

/** 256-bit picture print. Two photos of the same moment differ in few bits. */
export function print16(px, w, h) {
  const s = new Float32Array(17 * 16), bits = new Uint8Array(256);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 17; x++) {
    const xa = Math.floor(x * w / 17), xb = Math.max(xa + 1, Math.floor((x + 1) * w / 17)), ya = Math.floor(y * h / 16), yb = Math.max(ya + 1, Math.floor((y + 1) * h / 16)); let t = 0, n = 0;
    const sx = Math.max(1, (xb - xa) >> 3), sy = Math.max(1, (yb - ya) >> 3);
    for (let j = ya; j < yb; j += sy) for (let i = xa; i < xb; i += sx) { const a = (j * w + i) * 4; t += .299 * px[a] + .587 * px[a + 1] + .114 * px[a + 2]; n++; }
    s[y * 17 + x] = t / n;
  }
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) bits[y * 16 + x] = s[y * 17 + x + 1] > s[y * 17 + x] ? 1 : 0;
  return bits;
}
export const bitsApart = (a, b) => { let n = 0; for (let i = 0; i < a.length; i++) n += a[i] !== b[i]; return n; };

/** The facts the cut-out checker looks at. p1 = first look, p2 = second (closer) look, both n×n. win maps look 2 into look 1. */
export function facts(p1, p2, n, win, kind) {
  let area = 0, soft = 0, sure = 0, per = 0, touch = 0, frame = 0, inter = 0, uni = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x, p = p2[i], on = p > .5; if (on) { area++; sure += p; } if (p > .1 && p < .9) soft++;
    if (on && ((x + 1 < n && p2[i + 1] <= .5) || (y + 1 < n && p2[i + n] <= .5) || (x && p2[i - 1] <= .5) || (y && p2[i - n] <= .5))) per++;
    const q = look(p1, n, win.x + (x + .5) * win.k - .5, win.y + (y + .5) * win.k - .5) > .5; if (on && q) inter++; if (on || q) uni++;
  }
  // how much of the photo's own edge the pet runs into (cut off by the frame)
  const L = Math.max(0, Math.round(win.px0)), T = Math.max(0, Math.round(win.py0)), R = Math.min(n - 1, Math.round(win.px1) - 1), B = Math.min(n - 1, Math.round(win.py1) - 1);
  for (let x = L; x <= R; x++) { if (win.py0 >= 0) { frame++; touch += p2[Math.min(n - 1, T + 1) * n + x] > .5; } if (win.py1 <= n) { frame++; touch += p2[Math.max(0, B - 1) * n + x] > .5; } }
  for (let y = T; y <= B; y++) { if (win.px0 >= 0) { frame++; touch += p2[y * n + Math.min(n - 1, L + 1)] > .5; } if (win.px1 <= n) { frame++; touch += p2[y * n + Math.max(0, R - 1)] > .5; } }
  const { size } = blobs(p2, n, n); let big = 0, tot = 0; for (let i = 1; i < size.length; i++) { big = Math.max(big, size[i]); tot += size[i]; }
  return { area: area / (n * n), soft: soft / Math.max(1, per), sure: area ? sure / area : 0, agree: uni ? inter / uni : 0, whole: tot ? big / tot : 0, round: area ? per / Math.sqrt(area) : 0, touch: frame ? touch / (R - L + B - T + 2) : 0, pet: 1 - kind[2] };
}

/** Sharpness of the pet itself: spread of the Laplacian inside the mask, on a grey n×n picture. */
export function sharp(rgb, m, n) {
  const g = new Float32Array(n * n); for (let i = 0; i < n * n; i++) g[i] = .299 * rgb[i] + .587 * rgb[i + n * n] + .114 * rgb[i + 2 * n * n];
  let s = 0, s2 = 0, c = 0;
  for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) { const i = y * n + x; if (m[i] < .9 || m[i - 1] < .9 || m[i + 1] < .9 || m[i - n] < .9 || m[i + n] < .9) continue; const l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - n] - g[i + n]; s += l; s2 += l * l; c++; }
  return c < 50 ? 0 : Math.sqrt(Math.max(0, s2 / c - (s / c) ** 2));
}

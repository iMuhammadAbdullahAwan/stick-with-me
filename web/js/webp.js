// WebP files that chat apps accept: 512×512, small, still or moving. Works the same in every browser, iPhone included.
import factory from '../vendor/webp/webp_enc.js';
const BASE = { target_size: 0, target_PSNR: 0, method: 4, sns_strength: 50, filter_strength: 60, filter_sharpness: 0, filter_type: 1, partitions: 0, segments: 4, pass: 1, show_compressed: 0, preprocessing: 0, autofilter: 0, partition_limit: 0, alpha_compression: 1, alpha_filtering: 1, alpha_quality: 90, lossless: 0, exact: 0, image_hint: 0, emulate_jpeg_size: 0, thread_level: 0, low_memory: 0, near_lossless: 100, use_delta_palette: 0, use_sharp_yuv: 0 };
let mod;
async function enc(img, quality, extra = {}) { mod ??= factory({ noInitialRun: true }); const m = await mod, r = m.encode(img.data, img.width, img.height, { ...BASE, ...extra, quality }); if (!r) throw new Error('Could not write the picture'); return new Uint8Array(r); }

export const LIMIT = { still: 100 * 1024, moving: 500 * 1024 };
/** One still sticker, best quality that fits under the size limit. */
export async function still(img, max = LIMIT.still) {
  for (const q of [88, 78, 68, 56, 44, 32, 20]) { const b = await enc(img, q); if (b.length <= max) return b; }
  return enc(img, 8, { alpha_quality: 40 });
}

const fcc = (b, o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
function chunks(b) { const out = [], v = new DataView(b.buffer, b.byteOffset); for (let o = 12; o + 8 <= b.length;) { const n = v.getUint32(o + 4, true); out.push({ id: fcc(b, o), raw: b.subarray(o, o + 8 + n + (n & 1)) }); o += 8 + n + (n & 1); } return out; }
const u24 = (a, o, v) => { a[o] = v & 255; a[o + 1] = v >> 8 & 255; a[o + 2] = v >> 16 & 255; };
function chunk(id, parts) { const n = parts.reduce((s, p) => s + p.length, 0), o = new Uint8Array(8 + n + (n & 1)); for (let i = 0; i < 4; i++) o[i] = id.charCodeAt(i); new DataView(o.buffer).setUint32(4, n, true); let k = 8; for (const p of parts) { o.set(p, k); k += p.length; } return o; }

/** Join still frames into one moving sticker (the public WebP container format). frames = [{img, ms}] */
export async function moving(frames, max = LIMIT.moving) {
  const { width: w, height: h } = frames[0].img;
  for (const q of [70, 58, 46, 34, 22, 12]) {
    const vp8x = new Uint8Array(10); vp8x[0] = 0x12; u24(vp8x, 4, w - 1); u24(vp8x, 7, h - 1);
    const body = [chunk('VP8X', [vp8x]), chunk('ANIM', [new Uint8Array([0, 0, 0, 0, 0, 0])])];
    for (const f of frames) {
      const head = new Uint8Array(16); u24(head, 6, w - 1); u24(head, 9, h - 1); u24(head, 12, f.ms); head[15] = 0x02 | 0x01; // no blending, clear after
      body.push(chunk('ANMF', [head, ...chunks(await enc(f.img, q, { alpha_quality: q > 40 ? 80 : 50 })).filter(c => ['ALPH', 'VP8 ', 'VP8L'].includes(c.id)).map(c => c.raw)]));
    }
    const n = body.reduce((s, p) => s + p.length, 0); if (n + 12 > max && q > 12) continue;
    const o = new Uint8Array(12 + n); o.set([82, 73, 70, 70]); new DataView(o.buffer).setUint32(4, 4 + n, true); o.set([87, 69, 66, 80], 8); let k = 12; for (const p of body) { o.set(p, k); k += p.length; }
    return o;
  }
}

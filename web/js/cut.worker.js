import * as ort from '../vendor/ort.wasm.min.mjs';
import { cutPet } from './cut.js';
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
// The runtime is 15 MB, or 4 MB packed. Many hosts do not pack .wasm files, so we ship a packed copy and open it here. If that fails, the runtime loads the plain file itself.
async function unpack(url) { const r = await fetch(url); if (!r.ok) throw new Error('no packed file'); const b = new Uint8Array(await r.arrayBuffer()); return b[0] === 0x1f && b[1] === 0x8b ? new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : b.buffer; }
let ready;
const boot = () => ready ??= (async () => {
  try { ort.env.wasm.wasmBinary ??= await unpack(new URL('../vendor/ort-wasm-simd-threaded.wasm.gz', import.meta.url)); } catch { /* the plain file is used */ }
  const [net, check] = await Promise.all([
    ort.InferenceSession.create(new URL('../models/petcut.onnx', import.meta.url).href, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }),
    fetch(new URL('../models/check.json', import.meta.url)).then(r => r.ok ? r.json() : null).catch(() => null)]);
  const run = async x => { const o = await net.run({ photo: new ort.Tensor('float32', x, [1, 3, 256, 256]) }); return { mask: o.mask.data, kind: o.kind.data, head: o.head.data, feat: o.feat?.data }; };
  return { run, check };
})();
onmessage = async ({ data: { id, img } }) => {
  try { const { run, check } = await boot(); if (!img) return postMessage({ id, ok: true }); const t = performance.now(), r = await cutPet(run, img, check); r.ms = performance.now() - t; postMessage({ id, ok: true, r }, r.alpha ? [r.alpha.buffer] : []); }
  catch (e) { ready = undefined; postMessage({ id, ok: false, error: String(e?.message || e) }); }
};

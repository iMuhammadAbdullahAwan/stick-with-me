// A tiny zip writer. Stickers are already compressed, so files are stored as they are.
const T = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ c >>> 1 : c >>> 1; return c >>> 0; });
const crc = b => { let c = ~0; for (let i = 0; i < b.length; i++) c = T[(c ^ b[i]) & 255] ^ c >>> 8; return ~c >>> 0; };
export function zip(files) { // [{name, data: Uint8Array|string}]
  const e = new TextEncoder(), out = [], dir = []; let at = 0; const d = new Date(), time = d.getHours() << 11 | d.getMinutes() << 5 | d.getSeconds() >> 1, day = d.getFullYear() - 1980 << 9 | d.getMonth() + 1 << 5 | d.getDate();
  for (const f of files) {
    const name = e.encode(f.name), data = typeof f.data === 'string' ? e.encode(f.data) : f.data, c = crc(data), L = new DataView(new ArrayBuffer(30)), C = new DataView(new ArrayBuffer(46));
    L.setUint32(0, 0x04034b50, true); C.setUint32(0, 0x02014b50, true); C.setUint16(4, 20, true); C.setUint32(42, at, true);
    for (const [v, o] of [[L, 4], [C, 6]]) { v.setUint16(o, 20, true); v.setUint16(o + 2, 0x0800, true); v.setUint16(o + 6, time, true); v.setUint16(o + 8, day, true); v.setUint32(o + 10, c, true); v.setUint32(o + 14, data.length, true); v.setUint32(o + 18, data.length, true); v.setUint16(o + 22, name.length, true); }
    out.push(new Uint8Array(L.buffer), name, data); dir.push(new Uint8Array(C.buffer), name); at += 30 + name.length + data.length;
  }
  const n = dir.reduce((s, p) => s + p.length, 0), E = new DataView(new ArrayBuffer(22)); E.setUint32(0, 0x06054b50, true); E.setUint16(8, files.length, true); E.setUint16(10, files.length, true); E.setUint32(12, n, true); E.setUint32(16, at, true);
  return new Blob([...out, ...dir, new Uint8Array(E.buffer)], { type: 'application/zip' });
}

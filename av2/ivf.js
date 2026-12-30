// Minimal IVF reader: returns { fourcc, width, height, rate, scale, frames: [{ pts, data }] }.
export function parseIvf(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (String.fromCharCode(...u8.subarray(0, 4)) !== 'DKIF') throw new Error('not an IVF file');
  const headerLen = dv.getUint16(6, true);
  const out = {
    fourcc: String.fromCharCode(...u8.subarray(8, 12)),
    width: dv.getUint16(12, true),
    height: dv.getUint16(14, true),
    rate: dv.getUint32(16, true),
    scale: dv.getUint32(20, true),
    frames: [],
  };
  let o = headerLen;
  while (o + 12 <= u8.length) {
    const size = dv.getUint32(o, true);
    const pts = Number(dv.getBigUint64(o + 4, true));
    o += 12;
    if (o + size > u8.length) break;
    out.frames.push({ pts, data: u8.subarray(o, o + size) });
    o += size;
  }
  return out;
}

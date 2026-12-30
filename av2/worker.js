// Module worker that decodes AV2 with dav2d compiled to WASM.
// In:  { type: 'init', threads, filters? }   -> { type: 'ready', version, variant }
//      { type: 'decode', id, data: Uint8Array } -> { type: 'frame', id, ms, width, height,
//                                                    frameType, buffer } (tight I420)
//      { type: 'reset' }                       -> { type: 'reset' }
let m = null;
let threads = 1;
let filters = -1;
let buf = 0;
let bufSize = 0;

function open() {
  const r = m._rv_open(threads, 1, filters);
  if (r < 0) throw new Error(`dav2d_open failed (${r})`);
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      threads = msg.threads || 1;
      filters = msg.filters ?? -1;
      const variant = threads > 1 ? 'mt' : 'st';
      const { default: create } = await import(`./dav2d-${variant}.js`);
      m = await create();
      open();
      self.postMessage({ type: 'ready', version: m.UTF8ToString(m._rv_version()), variant });
    } else if (msg.type === 'reset') {
      m._rv_close();
      open();
      self.postMessage({ type: 'reset' });
    } else if (msg.type === 'decode') {
      const data = msg.data;
      if (data.length > bufSize) {
        if (buf) m._rv_free(buf);
        bufSize = Math.max(data.length, 1 << 20);
        buf = m._rv_malloc(bufSize);
      }
      m.HEAPU8.set(data, buf);
      const t0 = performance.now();
      const r = m._rv_decode(buf, data.length);
      const ms = performance.now() - t0;
      if (r !== 1) {
        self.postMessage({ type: 'frame', id: msg.id, ms, error: r });
        return;
      }
      const t1 = performance.now();
      const info = m.HEAP32.subarray(m._rv_info() >> 2, (m._rv_info() >> 2) + 10);
      const [w, h, sy, suv, py, pu, pv, , , frameType] = info;
      const cw = w >> 1, ch = h >> 1;
      const out = new Uint8Array(w * h + 2 * cw * ch);
      const heap = m.HEAPU8;
      for (let y = 0; y < h; y++) out.set(heap.subarray(py + y * sy, py + y * sy + w), y * w);
      for (let y = 0; y < ch; y++) {
        out.set(heap.subarray(pu + y * suv, pu + y * suv + cw), w * h + y * cw);
        out.set(heap.subarray(pv + y * suv, pv + y * suv + cw), w * h + cw * ch + y * cw);
      }
      self.postMessage({ type: 'frame', id: msg.id, ms, copyMs: performance.now() - t1, width: w, height: h,
        frameType, buffer: out.buffer }, [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, message: String(err?.message ?? err) });
  }
};

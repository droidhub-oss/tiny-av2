// Frame sources for the tiny-decode page. Each one turns a stream into I420
// frames: { width, height, y, u, v, strideY, strideUV, decodeMs, copyMs }.
//   Av2Decoder        dav2d in a WASM worker (one or more threads)
//   WebCodecsDecoder  the browser's VP9/AV1 decoder (hardware when it has one)
//   RawSource         the uncompressed 720p source, for reference
import { parseIvf } from './ivf.js';

function planesFromTight(buffer, width, height) {
  const cw = width >> 1, ch = height >> 1;
  const all = new Uint8Array(buffer);
  return {
    width, height, strideY: width, strideUV: cw,
    y: all.subarray(0, width * height),
    u: all.subarray(width * height, width * height + cw * ch),
    v: all.subarray(width * height + cw * ch),
  };
}

export async function fetchIvf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return parseIvf(new Uint8Array(await r.arrayBuffer()));
}

export class Av2Decoder {
  constructor({ threads = 1 } = {}) {
    this.threads = threads;
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.pending = new Map();
    this.nextId = 1;
    this.ready = new Promise((resolve, reject) => {
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') { this.version = m.version; this.variant = m.variant; resolve(); return; }
        if (m.type === 'reset') { this.pending.get('reset')?.(); this.pending.delete('reset'); return; }
        const p = this.pending.get(m.id);
        if (!p) { if (m.type === 'error') reject(new Error(m.message)); return; }
        this.pending.delete(m.id);
        if (m.type === 'error' || 'error' in m) p.reject(new Error(m.message ?? `The AV2 decoder returned no picture (${m.error})`));
        else p.resolve({ ...planesFromTight(m.buffer, m.width, m.height), decodeMs: m.ms, copyMs: m.copyMs, frameType: m.frameType });
      };
      this.worker.onerror = (e) => reject(new Error(e.message));
    });
    this.worker.postMessage({ type: 'init', threads });
  }

  get label() { return `dav2d WASM, ${this.threads} thread${this.threads > 1 ? 's' : ''}`; }

  /** @param {{ data: Uint8Array }} frame */
  decode(frame) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'decode', id, data: frame.data });
    });
  }

  reset() {
    return new Promise((resolve) => { this.pending.set('reset', resolve); this.worker.postMessage({ type: 'reset' }); });
  }

  close() { this.worker.terminate(); }
}

const CODECS = { vp9: 'vp09.00.31.08', av1: 'av01.0.05M.08' };

/**
 * RGB frame -> I420, limited-range BT.709 (what the test streams are). Firefox
 * hands out every decoded frame as BGRX. The 8-bit round trip costs well under
 * the coding error, but it takes a few ms, which is counted as copy time.
 */
export function rgbToI420(rgb, stride, w, h, bgr) {
  const cw = w >> 1, ch = h >> 1;
  const y = new Uint8Array(w * h), u = new Uint8Array(cw * ch), v = new Uint8Array(cw * ch);
  const ri = bgr ? 2 : 0, bi = bgr ? 0 : 2;
  for (let j = 0; j < h; j++) {
    for (let i = 0, o = j * stride, d = j * w; i < w; i++, o += 4, d++) {
      y[d] = 16.5 + 0.182586 * rgb[o + ri] + 0.614231 * rgb[o + 1] + 0.062007 * rgb[o + bi];
    }
  }
  for (let j = 0; j < ch; j++) {
    for (let i = 0; i < cw; i++) {
      const a = 2 * j * stride + 8 * i, b = a + stride;
      const r = (rgb[a + ri] + rgb[a + 4 + ri] + rgb[b + ri] + rgb[b + 4 + ri]) / 4;
      const g = (rgb[a + 1] + rgb[a + 5] + rgb[b + 1] + rgb[b + 5]) / 4;
      const bl = (rgb[a + bi] + rgb[a + 4 + bi] + rgb[b + bi] + rgb[b + 4 + bi]) / 4;
      u[j * cw + i] = 128.5 - 0.100644 * r - 0.338572 * g + 0.439216 * bl;
      v[j * cw + i] = 128.5 + 0.439216 * r - 0.398942 * g - 0.040274 * bl;
    }
  }
  return { y, u, v, strideY: w, strideUV: cw };
}

export class WebCodecsDecoder {
  constructor({ codec, width, height, hardwareAcceleration = 'no-preference' }) {
    this.codecName = codec;
    this.config = { codec: CODECS[codec], codedWidth: width, codedHeight: height, hardwareAcceleration, optimizeForLatency: true };
    this.queue = [];
    this.ready = this.#open();
  }

  get label() { return `WebCodecs ${this.codecName.toUpperCase()}${this.software ? ' (software)' : ''}`; }

  async #open() {
    const support = await VideoDecoder.isConfigSupported(this.config);
    if (!support.supported) throw new Error(`${this.config.codec} not supported`);
    this.#create();
  }

  #create() {
    const decoder = new VideoDecoder({
      output: (frame) => { if (decoder === this.decoder) this.#onFrame(frame); else frame.close(); },
      error: (e) => { if (decoder === this.decoder) this.#next()?.reject(e); },
    });
    this.decoder = decoder;
    this.decoder.configure(this.config);
    this.n = 0;
  }

  #next() {
    const p = this.queue.shift();
    if (p) clearTimeout(p.timer);
    return p;
  }

  async #onFrame(frame) {
    const p = this.#next();
    if (!p) { frame.close(); return; }
    const decodeMs = performance.now() - p.t0;
    const t1 = performance.now();
    if (p.skip) { frame.close(); p.resolve(null); return; }
    try {
      const { codedWidth: w, codedHeight: h, format } = frame;
      // Chrome: hardware frames come as NV12, software as I420. Firefox: BGRX.
      const size = frame.allocationSize();
      const raw = new Uint8Array(size);
      const layout = await frame.copyTo(raw);
      const cw = w >> 1, ch = h >> 1;
      let out;
      if (format === 'I420') {
        out = { y: raw.subarray(layout[0].offset), strideY: layout[0].stride,
                u: raw.subarray(layout[1].offset), v: raw.subarray(layout[2].offset), strideUV: layout[1].stride };
      } else if (format === 'NV12') {
        const u = new Uint8Array(cw * ch), v = new Uint8Array(cw * ch);
        const uv = layout[1];
        for (let y = 0; y < ch; y++) {
          const row = uv.offset + y * uv.stride;
          for (let x = 0; x < cw; x++) { u[y * cw + x] = raw[row + 2 * x]; v[y * cw + x] = raw[row + 2 * x + 1]; }
        }
        out = { y: raw.subarray(layout[0].offset), strideY: layout[0].stride, u, v, strideUV: cw };
      } else if (/^(BGR|RGB)[XA]$/.test(format)) {
        out = rgbToI420(raw.subarray(layout[0].offset), layout[0].stride, w, h, format[0] === 'B');
      } else {
        throw new Error(`Can't read this browser's ${format} video frames. Try Chrome.`);
      }
      this.software = format === 'I420';
      p.resolve({ width: w, height: h, ...out, decodeMs, copyMs: performance.now() - t1 });
    } catch (e) {
      p.reject(e);
    } finally {
      frame.close();
    }
  }

  /** skip: decode only to keep the stream going, and don't read the pixels. */
  decode(frame, { skip = false } = {}) {
    const key = this.n++ === 0;
    return new Promise((resolve, reject) => {
      const p = { resolve, reject, skip, t0: performance.now() };
      // Hardware decoders can stop without reporting an error.
      p.timer = setTimeout(() => {
        const i = this.queue.indexOf(p);
        if (i >= 0) this.queue.splice(i, 1);
        this.stalled = true;
        reject(new Error(`The browser's ${this.codecName.toUpperCase()} decoder stopped. Press Play to start again.`));
      }, 3000);
      this.queue.push(p);
      this.decoder.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: frame.pts * 33333, data: frame.data }));
    });
  }

  /** Start over from the keyframe, with a new decoder if this one failed. */
  async reset() {
    this.queue.forEach((p) => clearTimeout(p.timer));
    this.queue.length = 0;
    if (this.stalled || this.decoder.state === 'closed') {
      this.close();
      this.stalled = false;
      this.#create();
    } else {
      this.decoder.reset();
      this.decoder.configure(this.config);
      this.n = 0;
    }
  }

  close() { try { this.decoder.close(); } catch { /* closed */ } }
}

/** The uncompressed 720p source, one frame per request. */
export class RawSource {
  constructor({ url, width = 1280, height = 720 }) {
    this.url = url; this.width = width; this.height = height;
    this.ready = Promise.resolve();
    this.n = 0;
  }

  get label() { return 'Uncompressed source'; }

  async decode() {
    const { width: w, height: h } = this;
    const size = (w * h * 3) / 2;
    const t0 = performance.now();
    const r = await fetch(`${this.url}?offset=${this.n++ * size}&length=${size}`);
    const buf = await r.arrayBuffer();
    return { ...planesFromTight(buf, w, h), decodeMs: 0, copyMs: performance.now() - t0 };
  }

  async reset() { this.n = 0; }
  close() {}
}

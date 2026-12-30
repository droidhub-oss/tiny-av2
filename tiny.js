// Tiny-decode page: two panes, each a stream -> decoder -> GPU upscaler ->
// canvas pipeline, played in lockstep at 30 fps, plus a timing bench.
import { Av2Decoder, WebCodecsDecoder, RawSource, fetchIvf } from './av2/decoders.js';
import { Upscaler, loadNet } from './sr/upscaler.js';

const $ = (s, el = document) => el.querySelector(s);
const FPS = 30;
const OUT_W = 1280, OUT_H = 720;

const STREAMS = {
  'src': {},
  'vp9-720': { codec: 'vp9', res: 720 },
  'av2-720': { codec: 'av2', res: 720 },
  'av2-480': { codec: 'av2', res: 480 },
  'av2-360': { codec: 'av2', res: 360 },
  'av1-360': { codec: 'av1', res: 360 },
  'vp9-360': { codec: 'vp9', res: 360 },
};
const UPSCALERS = {
  'cnn-m': 'AI (medium network)',
  'cnn-s': 'AI (small network)',
  'cnn-l': 'AI (large network)',
  'bicubic': 'Bicubic, no AI',
  'bilinear': 'Bilinear, no AI',
};
// What each side can show: a stream and, for the small ones, how it is enlarged.
const SETUPS = [
  [null, [
    ['src', 'Original'],
  ]],
  ['Full size', [
    ['vp9-720', 'VP9 720p'],
    ['av2-720', 'AV2 720p'],
  ]],
  ['Small AV2, enlarged', [
    ['av2-360/cnn-m', 'AV2 360p, AI upscale'],
    ['av2-360/cnn-s', 'AV2 360p, AI upscale (small network)'],
    ['av2-360/cnn-l', 'AV2 360p, AI upscale (large network)'],
    ['av2-360/bicubic', 'AV2 360p, no AI (bicubic)'],
    ['av2-360/bilinear', 'AV2 360p, no AI (bilinear)'],
    ['av2-480/cnn-m', 'AV2 480p, AI upscale'],
    ['av2-480/bicubic', 'AV2 480p, no AI (bicubic)'],
  ]],
  ['Other codecs, enlarged', [
    ['av1-360/cnn-m', 'AV1 360p, AI upscale'],
    ['av1-360/bicubic', 'AV1 360p, no AI (bicubic)'],
    ['vp9-360/cnn-m', 'VP9 360p, AI upscale'],
    ['vp9-360/bicubic', 'VP9 360p, no AI (bicubic)'],
  ]],
];
const SETUP_IDS = SETUPS.flatMap(([, items]) => items.map(([id]) => id));
/** 'av2-360' or 'av2-360/bicubic' -> a menu entry, or null. */
const setupId = (id) => [id, `${id}/cnn-m`].find((x) => SETUP_IDS.includes(x)) ?? null;

// WASM threads need the COOP/COEP headers, which static hosts don't send.
const canThread = globalThis.crossOriginIsolated === true;

const state = { manifest: null, device: null, nets: {}, playing: false, frame: 0, busy: false };
const showError = (e) => { const el = $('#error'); el.hidden = false; el.textContent = String(e?.message ?? e); console.error(e); };
const clearError = () => { const el = $('#error'); el.hidden = true; el.textContent = ''; };

async function initGpu() {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter.');
  const features = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
  state.device = await adapter.requestDevice({ requiredFeatures: features });
  const info = adapter.info ?? {};
  state.adapterInfo = { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description };
  state.device.lost.then((i) => showError(`GPU device lost: ${i.message}`));
}

async function net(name) {
  state.nets[name] ??= loadNet(`sr/weights-${name.slice(4)}.json`);
  return state.nets[name];
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
const p95 = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(s.length * 0.95))] : NaN; };
const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN;
const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : '–');
const f2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : '–');

function psnr(a, b) {
  let se = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; se += d * d; }
  const mse = se / a.length;
  return mse === 0 ? 99 : 10 * Math.log10((255 * 255) / mse);
}

const setStatus = (text) => { const el = $('#status'); el.hidden = !text; el.textContent = text ?? ''; };

// The original video. The local server reads single uncompressed frames; a
// static host has a near-lossless stream instead (manifest clips[].ref).
const original = { clip: null, ivf: null, decoder: null, next: 0, frame: null };

async function originalIvf(clip) {
  if (original.clip !== clip) {
    original.decoder?.close();
    Object.assign(original, { clip, decoder: null, next: 0 });
    const { ref, refMB } = state.manifest.clips[clip];
    setStatus(`Loading the original video (${refMB} MB)…`);
    original.ivf = fetchIvf(`media/${ref}`).finally(() => setStatus(null));
    original.ivf.catch(() => { original.clip = null; });
  }
  return original.ivf;
}

const newVp9 = (ivf) => new WebCodecsDecoder({ codec: 'vp9', width: ivf.width, height: ivf.height });

function sourceLuma(clip, n) {
  const c = state.manifest.clips[clip];
  if (!c.ref) {
    const size = OUT_W * OUT_H;
    return fetch(`media/${c.luma}?offset=${n * size}&length=${size}`)
      .then(async (r) => new Uint8Array(await r.arrayBuffer()));
  }
  // Both sides ask for the same frame, so decode it once.
  if (original.frame?.clip === clip && original.frame.n === n) return original.frame.luma;
  const before = original.frame?.luma.catch(() => {});
  const luma = (async () => {
    await before;
    const ivf = await originalIvf(clip);
    if (!original.decoder) { original.decoder = newVp9(ivf); await original.decoder.ready; original.next = 0; }
    if (n < original.next) { await original.decoder.reset(); original.next = 0; }
    try {
      while (original.next < n) await original.decoder.decode(ivf.frames[original.next++], { skip: true });
      original.next++;
      const f = await original.decoder.decode(ivf.frames[n]);
      return tightLuma(f);
    } catch (e) { original.next = Infinity; original.frame = null; throw e; }
  })();
  original.frame = { clip, n, luma };
  return luma;
}

function tightLuma({ y, strideY, width, height }) {
  if (strideY === width) return y.subarray(0, width * height);
  const out = new Uint8Array(width * height);
  for (let j = 0; j < height; j++) out.set(y.subarray(j * strideY, j * strideY + width), j * width);
  return out;
}

function findStream(clip, key, kbps) {
  const s = STREAMS[key];
  return state.manifest.streams.find((x) => x.clip === clip && x.codec === s.codec && x.res === s.res && x.kbps === kbps);
}

// One stream -> decoder -> upscaler -> canvas.
class Pipeline {
  constructor(canvas) {
    this.canvas = canvas;
    this.upscalers = {};
    this.decoder = null;
    this.key = null;
    this.stats = [];
  }

  async load({ clip, key, kbps, threads, upscaler }) {
    this.decoder?.close();
    this.decoder = null;
    this.key = key; this.clip = clip; this.upscalerName = upscaler;
    this.stats = [];
    this.last = null;
    if (key === 'src') {
      this.stream = null;
      const { ref, i420 } = state.manifest.clips[clip];
      this.ivf = ref ? await originalIvf(clip) : null;
      this.decoder = ref ? newVp9(this.ivf) : new RawSource({ url: `media/${i420}` });
    } else {
      this.stream = findStream(clip, key, kbps);
      if (!this.stream) throw new Error(`No ${key} stream at ${kbps} kbps for ${clip}`);
      this.ivf = await fetchIvf(`media/${this.stream.file}`);
      const { codec } = STREAMS[key];
      this.decoder = codec === 'av2'
        ? new Av2Decoder({ threads })
        : new WebCodecsDecoder({ codec, width: this.ivf.width, height: this.ivf.height });
    }
    await this.decoder.ready;
    await this.#upscaler();
  }

  async #upscaler() {
    const lowRes = this.stream && this.stream.res < 720;
    const name = lowRes ? this.upscalerName : 'bilinear';
    if (!this.upscalers[name]) {
      const n = name.startsWith('cnn') ? await net(name) : null;
      this.upscalers[name] = new Upscaler(state.device, { canvas: this.canvas, net: n, timestamps: true });
      if (!n) this.upscalers[name].setMode(name);
    }
    this.up = this.upscalers[name];
    this.activeUpscaler = name;
  }

  /** Switch how the current stream is enlarged, and redraw the frame on screen. */
  async setUpscaler(name) {
    this.upscalerName = name;
    await this.#upscaler();
    this.stats = [];
    if (this.last) this.stats.push(await this.#show({ ...this.last, t0: performance.now() }, { measure: $('#psnr').checked }));
  }

  /** Decode, upload and draw frame n. Returns per-frame timings. */
  async step(n, { measure = false, wait = false } = {}) {
    if (n === 0) await this.decoder.reset();
    const t0 = performance.now();
    const frame = await this.decoder.decode(this.ivf ? this.ivf.frames[n] : null);
    this.last = { n, frame, t0, deliverMs: performance.now() - t0 };
    const s = await this.#show(this.last, { measure, wait });
    this.stats.push(s);
    if (this.stats.length > 90) this.stats.shift();
    return s;
  }

  async #show({ n, frame, t0, deliverMs }, { measure = false, wait = false } = {}) {
    const uploadMs = this.up.upload(frame);
    const rb = this.up.render({ readback: measure });
    let quality = null;
    if (rb) {
      const [shown, ref] = await Promise.all([rb, this.key === 'src' && this.ivf ? tightLuma(frame) : sourceLuma(this.clip, n)]);
      quality = psnr(shown, ref);
    }
    if (wait) await state.device.queue.onSubmittedWorkDone();
    return {
      n, decodeMs: frame.decodeMs, copyMs: frame.copyMs, deliverMs, uploadMs,
      totalMs: performance.now() - t0, gpu: this.up.lastGpu, psnr: quality, w: frame.width, h: frame.height,
    };
  }
}

// ---------- UI ----------

const panes = [...document.querySelectorAll('figure[data-pane]')].map((fig, i) => ({
  fig, i, pipe: new Pipeline($('canvas', fig)), setup: $('.setup', fig), body: $('.stats tbody', fig),
}));

function fill(select, entries, value) {
  select.innerHTML = '';
  for (const [v, label] of entries) select.add(new Option(label, v, false, v === value));
}

function renderStats(p) {
  const st = p.pipe.stats;
  const s = p.pipe.stream;
  const gpu = st.map((x) => x.gpu).filter(Boolean);
  const q = st.map((x) => x.psnr).filter((x) => x != null);
  const lowRes = s && s.res < 720;
  const rows = [
    ['Stream', s ? `${s.width}×${s.height}, ${s.actualKbps} kbps` : (p.pipe.ivf ? '1280×720, near-lossless copy' : '1280×720, uncompressed')],
    ['Decoder', p.pipe.decoder?.label ?? '–'],
    ['Decode', s ? `${f2(median(st.map((x) => x.decodeMs)))} ms median · ${f2(p95(st.map((x) => x.decodeMs)))} p95` : '–'],
    ['Enlarged with', lowRes ? UPSCALERS[p.pipe.activeUpscaler] : 'Nothing, already 720p'],
    ['GPU per frame', `${f2(median(gpu.map((x) => x.gpuMs)))} ms`],
    ['Match to original (PSNR)', q.length ? (mean(q) >= 99 ? 'Identical' : `${f2(mean(q))} dB`) : '–'],
  ];
  p.body.innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
}

function fillSetups(select, value) {
  select.replaceChildren(...SETUPS.map(([group, items]) => {
    const options = items.map(([id, label]) => new Option(label, id, false, id === value));
    if (!group) return options[0];
    const el = document.createElement('optgroup');
    el.label = group;
    el.append(...options);
    return el;
  }));
}

function settings(p) {
  const [key, upscaler = 'cnn-m'] = p.setup.value.split('/');
  return { clip: $('#clip').value, kbps: Number($('#rate').value), threads: Number($('#threads').value), key, upscaler };
}

// Everything that touches the two decoders runs one at a time: a frame, a menu
// change, the bench. A step during a slow menu change waits its turn.
let queue = Promise.resolve();
let waiting = 0;
function exclusive(fn) {
  waiting++;
  state.busy = true;
  const run = queue.then(fn).finally(() => { state.busy = --waiting > 0; });
  queue = run.catch(() => {});
  return run;
}

let changes = 0;
function reload(which = panes) {
  const id = ++changes;
  for (const p of which) p.change = id;
  return exclusive(async () => {
    // Skip a change that a later one has already replaced.
    const now = which.filter((p) => p.change === id);
    if (!now.length) return;
    clearError();
    try {
      let restart = false;
      for (const p of now) {
        const s = settings(p);
        const stream = [s.clip, s.key, s.kbps, s.threads].join();
        // Same stream, enlarged another way: keep the place, just redraw.
        if (p.loaded === stream && p.pipe.last) { await p.pipe.setUpscaler(s.upscaler); continue; }
        p.loaded = null;
        await p.pipe.load(s);
        p.loaded = stream;
        restart = true;
      }
      if (restart) { state.frame = 0; await showFrame(); } else now.forEach(renderStats);
      // Hide, never grey out, what doesn't apply to the chosen streams.
      $('#threads').closest('label').hidden = !canThread || !panes.some((p) => p.pipe.key?.startsWith('av2'));
    } catch (e) { pause(); showError(e); }
  });
}

/** Show the next frame on both sides. */
async function showFrame() {
  // Measuring slows playback, so while playing do every fifth frame.
  const measure = $('#psnr').checked && (!state.playing || state.frame % 5 === 0);
  // Let both sides finish even if one fails, then start over from the
  // keyframe: a decoder that missed or repeated a frame can't carry on.
  const done = await Promise.allSettled(panes.map((p) => p.pipe.step(state.frame, { measure })));
  const failed = done.find((d) => d.status === 'rejected');
  if (failed) { state.frame = 0; throw failed.reason; }
  state.frame = (state.frame + 1) % state.manifest.frames;
  panes.forEach(renderStats);
}
const stepAll = () => exclusive(showFrame);

function play() {
  clearError();
  state.playing = true;
  $('#play').textContent = 'Pause';
  let due = performance.now();
  const tick = async () => {
    if (!state.playing) return;
    try { await stepAll(); } catch (e) { showError(e); pause(); }
    // Keep to the clock, so timer lateness doesn't add up; don't race to catch up.
    due = Math.max(due + 1000 / FPS, performance.now() - 1000 / FPS);
    if (state.playing) setTimeout(tick, Math.max(0, due - performance.now()));
  };
  tick();
}

function pause() { state.playing = false; $('#play').textContent = 'Play'; }

function setupZoom() {
  const apply = (ox, oy) => {
    const z = Number($('#zoom').value);
    for (const p of panes) {
      const c = $('canvas', p.fig);
      c.style.transformOrigin = `${ox * 100}% ${oy * 100}%`;
      c.style.transform = z > 1 ? `scale(${z})` : '';
      $('.viewport', p.fig).classList.toggle('zoomed', z > 1);
    }
  };
  for (const p of panes) {
    $('.viewport', p.fig).addEventListener('pointermove', (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      apply((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    });
  }
  $('#zoom').addEventListener('change', () => apply(0.5, 0.5));
}

// ---------- Timing bench ----------

// Configs the bench runs for one clip and bitrate.
export const BENCH_CONFIGS = [
  { key: 'av2-360', upscaler: 'bilinear', threads: 1 },
  { key: 'av2-360', upscaler: 'bicubic', threads: 1 },
  { key: 'av2-360', upscaler: 'cnn-s', threads: 1 },
  { key: 'av2-360', upscaler: 'cnn-m', threads: 1 },
  { key: 'av2-360', upscaler: 'cnn-l', threads: 1 },
  { key: 'av2-480', upscaler: 'cnn-m', threads: 1 },
  { key: 'av2-720', upscaler: 'bilinear', threads: 1 },
  { key: 'av2-720', upscaler: 'bilinear', threads: 2 },
  { key: 'av2-720', upscaler: 'bilinear', threads: 4 },
  { key: 'av1-360', upscaler: 'cnn-m', threads: 1 },
  { key: 'vp9-360', upscaler: 'cnn-m', threads: 1 },
  { key: 'vp9-720', upscaler: 'bilinear', threads: 1 },
];

function bench(options) {
  pause();
  return exclusive(() => runBench(options));
}

async function runBench({ clip, kbps, configs = BENCH_CONFIGS, frames } = {}) {
  clip ??= $('#clip').value;
  kbps ??= Number($('#rate').value);
  const canvas = document.createElement('canvas');
  canvas.width = OUT_W; canvas.height = OUT_H;
  const pipe = new Pipeline(canvas);
  const rows = [];
  for (const c of configs) {
    if (c.threads > 1 && !canThread) continue;
    try {
      await pipe.load({ clip, kbps, ...c });
    } catch (e) {
      rows.push({ ...c, error: String(e.message ?? e) });
      continue;
    }
    const n = Math.min(frames ?? pipe.ivf.frames.length, pipe.ivf.frames.length);
    const all = [];
    // Two passes: the first warms up the JIT and the GPU pipelines.
    for (let pass = 0; pass < 2; pass++) {
      all.length = 0;
      for (let i = 0; i < n; i++) all.push(await pipe.step(i, { wait: true }));
    }
    // Timestamp results arrive a frame late; give the last one a moment.
    await new Promise((r) => setTimeout(r, 50));
    const inter = all.slice(1);
    const gpu = all.map((x) => x.gpu).filter(Boolean);
    rows.push({
      clip, kbps, ...c, decoder: pipe.decoder.label, actualKbps: pipe.stream.actualKbps,
      w: all[0].w, h: all[0].h,
      keyDecodeMs: +all[0].decodeMs.toFixed(2),
      decodeMs: +median(inter.map((x) => x.decodeMs)).toFixed(2),
      decodeP95: +p95(inter.map((x) => x.decodeMs)).toFixed(2),
      copyMs: +median(inter.map((x) => x.copyMs)).toFixed(2),
      uploadMs: +median(inter.map((x) => x.uploadMs)).toFixed(2),
      cnnMs: gpu.length ? +median(gpu.map((x) => x.cnnMs)).toFixed(3) : null,
      gpuMs: gpu.length ? +median(gpu.map((x) => x.gpuMs)).toFixed(3) : null,
      totalMs: +median(inter.map((x) => x.totalMs)).toFixed(2),
      totalP95: +p95(inter.map((x) => x.totalMs)).toFixed(2),
    });
    pipe.decoder.close();
  }
  return rows;
}

function benchTable(rows) {
  const cols = [['key', 'Stream'], ['upscaler', 'Upscaler'], ['threads', 'Threads'], ['actualKbps', 'kbps'],
    ['decodeMs', 'Decode ms'], ['decodeP95', 'p95'], ['keyDecodeMs', 'Keyframe'],
    ['gpuMs', 'GPU ms'], ['totalMs', 'Bytes → GPU done'], ['totalP95', 'p95']];
  const head = cols.map(([, h]) => `<th>${h}</th>`).join('');
  const body = rows.map((r) => `<tr>${cols.map(([k]) => `<td>${r.error && k !== 'key' ? (k === 'upscaler' ? r.error : '') : (r[k] ?? '–')}</td>`).join('')}</tr>`).join('');
  return `<table class="compare"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

// ---------- Checks used by bench/tiny.js ----------

/** The displayed 720p luma of frame n, for comparing the shader with PyTorch. */
async function displayedLuma({ clip, key, kbps, upscaler, n }) {
  const canvas = document.createElement('canvas');
  canvas.width = OUT_W; canvas.height = OUT_H;
  const pipe = new Pipeline(canvas);
  await pipe.load({ clip, key, kbps, threads: 1, upscaler });
  let y = null;
  for (let i = 0; i <= n; i++) {
    if (i < n) { await pipe.step(i); continue; }
    const frame = await pipe.decoder.decode(pipe.ivf.frames[i]);
    pipe.up.upload(frame);
    y = await pipe.up.render({ readback: true });
  }
  pipe.decoder.close();
  return Array.from(y);
}

async function main() {
  try {
    await initGpu();
    const r = await fetch('media/manifest.json');
    if (!r.ok) throw new Error('No streams yet: run `bun bench/tiny-encode.js` first.');
    state.manifest = await r.json();
    const clips = Object.keys(state.manifest.clips);
    fill($('#clip'), clips.map((c) => [c, c]), 'people');
    const rates = [...new Set(state.manifest.streams.map((s) => s.kbps))].sort((a, b) => a - b);
    fill($('#rate'), rates.map((k) => [String(k), `${k} kbps`]), '300');
    const params = new URLSearchParams(location.search);
    const defaults = [setupId(params.get('left')) ?? 'src', setupId(params.get('right')) ?? 'av2-360/cnn-m'];
    panes.forEach((p, i) => {
      fillSetups(p.setup, defaults[i]);
      p.setup.addEventListener('change', () => reload([p]));
    });
    for (const id of ['#clip', '#rate', '#threads']) $(id).addEventListener('change', () => reload());
    $('#play').addEventListener('click', () => (state.playing ? pause() : play()));
    $('#step').addEventListener('click', () => { pause(); if (!state.busy) stepAll().catch(showError); });
    $('#bench').addEventListener('click', async () => {
      $('#bench').disabled = true;
      $('#bench-out').textContent = 'Running…';
      try { $('#bench-out').innerHTML = benchTable(await bench()); } catch (e) { showError(e); }
      $('#bench').disabled = false;
    });
    setupZoom();
    window.tiny = { bench, displayedLuma, state, BENCH_CONFIGS };
    await reload();
    window.tinyReady = true;
  } catch (e) {
    showError(e);
    window.tinyReady = 'error';
  }
}

main();

// GPU side of the tiny-decode pipeline: upload decoded I420 planes, upscale
// the luma (a trained CNN in compute shaders, or plain bilinear / bicubic in
// the fragment shader), convert to RGB and draw, all in one submit.
//
// The CNN is sr/train.py's network: 3x3 convolutions with ReLU, the last one
// producing 4 channels that land on each 2x2 output block (pixel shuffle),
// added to a bilinear upscale of the input. Feature maps live in rgba16float
// texture arrays, 4 channels per layer. Weights are mat4x4 blocks: one per
// (4 output channels, tap, 4 input channels), so each tap is one mat-vec.

const PRESENT_MODES = { bilinear: 0, bicubic: 1, cnn: 2, nearest: 3 };

function convShader(cin4, cout4, first, last) {
  const src = first ? 'texture_2d<f32>' : 'texture_2d_array<f32>';
  const load = first ? 'vec4f(textureLoad(src, p, 0).r, 0, 0, 0)' : 'textureLoad(src, p, i, 0)';
  const dst = last ? 'texture_storage_2d<rgba16float, write>' : 'texture_storage_2d_array<rgba16float, write>';
  const store = last ? `
  // Pixel shuffle onto the 2x output, plus a bilinear upscale of the input
  // (half-pixel centres, edge clamp: torch's align_corners=False).
  let h = acc[0];
  let sz = vec2i(size);
  for (var k = 0u; k < 4u; k++) {
    let d = vec2u(k % 2u, k / 2u);
    let s = vec2f(gid.xy) + select(vec2f(0.25), vec2f(-0.25), d == vec2u(0u));
    let s0 = floor(s);
    let f = s - s0;
    let a = clamp(vec2i(s0), vec2i(0), sz - 1);
    let b = clamp(vec2i(s0) + 1, vec2i(0), sz - 1);
    let base = mix(mix(textureLoad(luma, a, 0).r, textureLoad(luma, vec2i(b.x, a.y), 0).r, f.x),
                   mix(textureLoad(luma, vec2i(a.x, b.y), 0).r, textureLoad(luma, b, 0).r, f.x), f.y);
    textureStore(dst, gid.xy * 2u + d, vec4f(base + h[k], 0, 0, 1));
  }` : `
  for (var o = 0u; o < COG; o++) { textureStore(dst, gid.xy, o, max(acc[o], vec4f(0))); }`;
  return /* wgsl */ `
const CIG = ${cin4}u;
const COG = ${cout4}u;
@group(0) @binding(0) var src: ${src};
@group(0) @binding(1) var dst: ${dst};
@group(0) @binding(2) var<storage, read> W: array<mat4x4f>;
@group(0) @binding(3) var<storage, read> B: array<vec4f>;
${last ? '@group(0) @binding(4) var luma: texture_2d<f32>;' : ''}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(src);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  var acc: array<vec4f, COG>;
  for (var o = 0u; o < COG; o++) { acc[o] = B[o]; }
  for (var t = 0u; t < 9u; t++) {
    let p = vec2i(gid.xy) + vec2i(i32(t % 3u) - 1, i32(t / 3u) - 1);
    // Zero padding, as in training.
    if (p.x < 0 || p.y < 0 || p.x >= i32(size.x) || p.y >= i32(size.y)) { continue; }
    for (var i = 0u; i < CIG; i++) {
      let v = ${load};
      for (var o = 0u; o < COG; o++) { acc[o] += W[(o * 9u + t) * CIG + i] * v; }
    }
  }
  ${store}
}`;
}

// Shared by the present and readback passes, so the readback (used for
// quality checks) sees exactly the luma that is drawn.
const LUMA_WGSL = /* wgsl */ `
struct P { mode: u32, matrix: u32, outW: f32, outH: f32 };
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var yTex: texture_2d<f32>;
@group(0) @binding(4) var upTex: texture_2d<f32>;
@group(0) @binding(5) var<uniform> params: P;

fn cubicW(t: f32) -> vec4f {
  let t2 = t * t; let t3 = t2 * t;
  return vec4f(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

// Catmull-Rom, 16 taps, edge clamp (sr/eval.py does the same).
fn bicubic(uv: vec2f) -> f32 {
  let sz = vec2i(textureDimensions(yTex));
  let s = uv * vec2f(sz) - 0.5;
  let i0 = floor(s);
  let wx = cubicW(s.x - i0.x);
  let wy = cubicW(s.y - i0.y);
  var acc = 0.0;
  for (var j = 0; j < 4; j++) {
    var row = 0.0;
    let y = clamp(i32(i0.y) + j - 1, 0, sz.y - 1);
    for (var i = 0; i < 4; i++) {
      let x = clamp(i32(i0.x) + i - 1, 0, sz.x - 1);
      row += wx[i] * textureLoad(yTex, vec2i(x, y), 0).r;
    }
    acc += wy[j] * row;
  }
  return acc;
}

fn lumaAt(uv: vec2f) -> f32 {
  switch params.mode {
    case 1u: { return bicubic(uv); }
    case 2u: { return textureSampleLevel(upTex, samp, uv, 0).r; }
    case 3u: {
      let sz = textureDimensions(yTex);
      return textureLoad(yTex, vec2u(uv * vec2f(sz)), 0).r;
    }
    default: { return textureSampleLevel(yTex, samp, uv, 0).r; }
  }
}`;

const PRESENT_SHADER = LUMA_WGSL + /* wgsl */ `
@group(0) @binding(2) var uTex: texture_2d<f32>;
@group(0) @binding(3) var vTex: texture_2d<f32>;

struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: V;
  o.pos = vec4f(xy * 2 - 1, 0, 1);
  o.uv = vec2f(xy.x, 1 - xy.y);
  return o;
}

@fragment fn fs(v: V) -> @location(0) vec4f {
  let y = lumaAt(v.uv);
  let u = textureSampleLevel(uTex, samp, v.uv, 0).r - 0.5;
  let w = textureSampleLevel(vTex, samp, v.uv, 0).r - 0.5;
  // Limited-range BT.709 (the test clips are HD).
  let yl = (y - 16.0 / 255.0) * (255.0 / 219.0);
  let cu = u * (255.0 / 224.0);
  let cv = w * (255.0 / 224.0);
  let rgb = vec3f(yl + 1.5748 * cv, yl - 0.1873 * cu - 0.4681 * cv, yl + 1.8556 * cu);
  return vec4f(clamp(rgb, vec3f(0), vec3f(1)), 1);
}`;

// Writes the displayed luma (at the output size) to a buffer for checks.
const READBACK_SHADER = LUMA_WGSL + /* wgsl */ `
@group(0) @binding(6) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.outW); let h = u32(params.outH);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(params.outW, params.outH);
  out[gid.y * w + gid.x] = u32(clamp(round(lumaAt(uv) * 255), 0, 255));
}`;

export class Upscaler {
  /**
   * @param {GPUDevice} device
   * @param {{ canvas: HTMLCanvasElement|OffscreenCanvas, net?: object, timestamps?: boolean }} opts
   */
  constructor(device, { canvas, net = null, timestamps = false }) {
    this.device = device;
    this.net = net;
    this.mode = net ? 'cnn' : 'bilinear';
    this.ctx = canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.canvas = canvas;
    this.inW = 0; this.inH = 0;
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const presentModule = device.createShaderModule({ code: PRESENT_SHADER });
    this.presentPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: presentModule, entryPoint: 'vs' },
      fragment: { module: presentModule, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.readbackPipeline = device.createComputePipeline({
      layout: 'auto', compute: { module: device.createShaderModule({ code: READBACK_SHADER }), entryPoint: 'main' },
    });
    if (net) this.#buildNet(net);
    this.timestamps = timestamps && device.features.has('timestamp-query');
    if (this.timestamps) {
      this.querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
      this.queryBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.queryRead = [0, 1].map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      this.queryIdx = 0;
    }
    this.lastGpu = null; // { cnnMs, gpuMs }
  }

  #buildNet(net) {
    const d = this.device;
    this.layers = net.layers.map((l, i) => {
      const first = i === 0, last = i === net.layers.length - 1;
      const cin4 = Math.ceil(l.cin / 4), cout4 = Math.ceil(l.cout / 4);
      // W[(o*9 + t)*CIG + i] = mat4 with column c = input channel i*4+c, row r = output o*4+r.
      const w = new Float32Array(cout4 * 9 * cin4 * 16);
      for (let o = 0; o < cout4; o++) for (let t = 0; t < 9; t++) for (let ig = 0; ig < cin4; ig++) {
        const base = ((o * 9 + t) * cin4 + ig) * 16;
        for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
          const co = o * 4 + r, ci = ig * 4 + c;
          if (co < l.cout && ci < l.cin) w[base + c * 4 + r] = l.w[((co * l.cin + ci) * 3 + Math.floor(t / 3)) * 3 + (t % 3)];
        }
      }
      const b = new Float32Array(cout4 * 4);
      l.b.forEach((v, j) => { b[j] = v; });
      const wBuf = d.createBuffer({ size: w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bBuf = d.createBuffer({ size: b.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(wBuf, 0, w);
      d.queue.writeBuffer(bBuf, 0, b);
      const pipeline = d.createComputePipeline({
        layout: 'auto',
        compute: { module: d.createShaderModule({ code: convShader(cin4, cout4, first, last) }), entryPoint: 'main' },
      });
      return { first, last, cin4, cout4, wBuf, bBuf, pipeline };
    });
    this.macsPerPixel = net.layers.reduce((s, l) => s + 9 * l.cin * l.cout, 0);
  }

  // (Re)allocate textures when the input size changes.
  #resize(w, h) {
    const d = this.device;
    this.inW = w; this.inH = h;
    const tex = (tw, th, format = 'r8unorm', extra = 0, layers = 1) => d.createTexture({
      size: [tw, th, layers], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | extra,
    });
    this.yTex = tex(w, h);
    this.uTex = tex(w >> 1, h >> 1);
    this.vTex = tex(w >> 1, h >> 1);
    this.upTex = tex(w * 2, h * 2, 'rgba16float', GPUTextureUsage.STORAGE_BINDING);
    if (this.layers) {
      // Two ping-pong feature textures, as many layers as the widest conv needs.
      const maxC4 = Math.max(...this.layers.map((l) => l.cout4));
      this.feat = [0, 1].map(() => tex(w, h, 'rgba16float', GPUTextureUsage.STORAGE_BINDING, maxC4));
      this.convGroups = this.layers.map((l, i) => {
        const srcView = l.first ? this.yTex.createView()
          : this.feat[(i - 1) % 2].createView({ dimension: '2d-array', arrayLayerCount: l.cin4 });
        const dstView = l.last ? this.upTex.createView()
          : this.feat[i % 2].createView({ dimension: '2d-array', arrayLayerCount: l.cout4 });
        const entries = [
          { binding: 0, resource: srcView },
          { binding: 1, resource: dstView },
          { binding: 2, resource: { buffer: l.wBuf } },
          { binding: 3, resource: { buffer: l.bBuf } },
        ];
        if (l.last) entries.push({ binding: 4, resource: this.yTex.createView() });
        return d.createBindGroup({ layout: l.pipeline.getBindGroupLayout(0), entries });
      });
    }
    this.presentGroup = d.createBindGroup({
      layout: this.presentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: this.yTex.createView() },
        { binding: 2, resource: this.uTex.createView() },
        { binding: 3, resource: this.vTex.createView() },
        { binding: 4, resource: this.upTex.createView() },
        { binding: 5, resource: { buffer: this.params } },
      ],
    });
  }

  setMode(mode) {
    if (mode === 'cnn' && !this.layers) throw new Error('no network loaded');
    this.mode = mode;
  }

  /**
   * Upload one I420 frame. planes: { width, height, y, u, v, strideY, strideUV }
   * (typed arrays; any byte offset). Returns ms spent in writeTexture calls.
   */
  upload(f) {
    const t0 = performance.now();
    if (f.width !== this.inW || f.height !== this.inH) this.#resize(f.width, f.height);
    const q = this.device.queue;
    q.writeTexture({ texture: this.yTex }, f.y, { bytesPerRow: f.strideY, rowsPerImage: f.height }, [f.width, f.height]);
    q.writeTexture({ texture: this.uTex }, f.u, { bytesPerRow: f.strideUV, rowsPerImage: f.height >> 1 }, [f.width >> 1, f.height >> 1]);
    q.writeTexture({ texture: this.vTex }, f.v, { bytesPerRow: f.strideUV, rowsPerImage: f.height >> 1 }, [f.width >> 1, f.height >> 1]);
    return performance.now() - t0;
  }

  /** Run the upscaler and draw to the canvas. Resolves GPU timings later (see lastGpu). */
  render({ readback = false } = {}) {
    const d = this.device;
    const outW = this.canvas.width, outH = this.canvas.height;
    d.queue.writeBuffer(this.params, 0, new Uint32Array([PRESENT_MODES[this.mode], 709, 0, 0]));
    d.queue.writeBuffer(this.params, 8, new Float32Array([outW, outH]));
    const enc = d.createCommandEncoder();
    const ts = this.timestamps;
    if (this.mode === 'cnn') {
      const pass = enc.beginComputePass(ts ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
      const gx = Math.ceil(this.inW / 8), gy = Math.ceil(this.inH / 8);
      this.layers.forEach((l, i) => {
        pass.setPipeline(l.pipeline);
        pass.setBindGroup(0, this.convGroups[i]);
        pass.dispatchWorkgroups(gx, gy);
      });
      pass.end();
    }
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
      ...(ts ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {}),
    });
    rp.setPipeline(this.presentPipeline);
    rp.setBindGroup(0, this.presentGroup);
    rp.draw(3);
    rp.end();
    let readBuf = null;
    if (readback) readBuf = this.#encodeReadback(enc, outW, outH);
    let qr = null;
    if (ts) {
      enc.resolveQuerySet(this.querySet, 0, 4, this.queryBuf, 0);
      qr = this.queryRead[this.queryIdx++ % 2];
      if (qr.mapState === 'unmapped') enc.copyBufferToBuffer(this.queryBuf, 0, qr, 0, 32);
      else qr = null;
    }
    d.queue.submit([enc.finish()]);
    if (qr) {
      const cnn = this.mode === 'cnn';
      qr.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(qr.getMappedRange().slice(0));
        qr.unmap();
        // gpuMs spans the whole frame's GPU work. On Apple GPUs the draw pass's
        // own begin timestamp lands with the compute pass's, so a separate
        // draw time is not meaningful there.
        this.lastGpu = { cnnMs: cnn ? Number(t[1] - t[0]) / 1e6 : 0, gpuMs: Number(t[3] - (cnn ? t[0] : t[2])) / 1e6 };
      }).catch(() => {});
    }
    return readBuf ? this.#finishReadback(readBuf, outW, outH) : null;
  }

  #encodeReadback(enc, w, h) {
    const d = this.device;
    const size = w * h * 4;
    if (!this.rbStorage || this.rbStorage.size !== size) {
      this.rbStorage = d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      this.rbMap = d.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    const group = d.createBindGroup({
      layout: this.readbackPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: this.yTex.createView() },
        { binding: 4, resource: this.upTex.createView() },
        { binding: 5, resource: { buffer: this.params } },
        { binding: 6, resource: { buffer: this.rbStorage } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.readbackPipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    enc.copyBufferToBuffer(this.rbStorage, 0, this.rbMap, 0, size);
    return this.rbMap;
  }

  async #finishReadback(buf, w, h) {
    await buf.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(buf.getMappedRange());
    const y = new Uint8Array(w * h);
    for (let i = 0; i < y.length; i++) y[i] = words[i];
    buf.unmap();
    return y;
  }
}

export async function loadNet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

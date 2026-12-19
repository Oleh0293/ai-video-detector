// ST-Fuse-Lite in the browser. Port of ios/STVD/STVD/Detector.swift (which mirrors stvd.fast.final.mid_features):
// 16 frames on an 8-fps grid over the central 2 s -> central square -> 320 -> 224 px -> CLIP ViT-B/16 class
// tokens of layers 4, 8, 12 -> mean, std and 11 trajectory statistics per layer -> logistic regression.
// Nothing leaves the page: the video is read from the visitor's disk and the model runs locally.

export const WINDOW = 16, FPS = 8, SIDE = 224, WIDTH = 768;

export class DetectorError extends Error {}

// ---------------------------------------------------------------- model
async function fetchParts(base, meta, onProgress) {
  const cache = await caches?.open?.('stvd-' + meta.id).catch(() => null);
  let done = 0;
  const out = new Uint8Array(meta.bytes);
  const part = async (p) => {
    const url = new URL(base + p.file, location.href).href;
    let res = await cache?.match(url);
    const cached = !!res;
    if (!res) res = await fetch(url);
    if (!res.ok) throw new DetectorError(`Не вдалося завантажити частину моделі (${res.status})`);
    const reader = res.body.getReader();
    let at = p.offset;
    try {
      for (;;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        out.set(value, at);
        at += value.length; done += value.length;
        onProgress?.(done / meta.bytes);
      }
      if (at !== p.offset + p.bytes) throw new DetectorError('Модель завантажилась не повністю, оновіть сторінку');
    } catch (e) { done -= at - p.offset; throw e; }
    if (cache && !cached) await cache.put(url, new Response(out.slice(p.offset, p.offset + p.bytes))).catch(() => {});
  };
  const queue = [...meta.parts];
  const worker = async () => {                        // three downloads at a time, each part retried twice
    for (let p; (p = queue.shift());) {
      for (let k = 0; ; k++) {
        try { await part(p); break; } catch (e) {
          if (k === 2) throw e instanceof DetectorError ? e : new DetectorError('Зв’язок обірвався під час завантаження моделі. Оновіть сторінку');
          await new Promise((r) => setTimeout(r, 800 * (k + 1)));
        }
      }
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  return out;
}

export async function loadDetector(base = 'model/', { onProgress, provider } = {}) {
  const [meta, lite] = await Promise.all(['encoder.json', 'lite_model.json'].map((f) => fetch(base + f).then((r) => r.json())));
  const bytes = await fetchParts(base, meta, onProgress);
  const tryList = provider ? [provider] : (navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']);
  let session, used, error;
  for (const ep of tryList) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      await session.run({ image: new ort.Tensor('float32', new Float32Array(3 * SIDE * SIDE), [1, 3, SIDE, SIDE]) });
      used = ep;
      break;
    } catch (e) { error = e; session = null; }
  }
  if (!session) throw new DetectorError('Браузер не зміг запустити модель: ' + (error?.message || error));
  return new Detector(session, lite, used);
}

// ---------------------------------------------------------------- frames
const once = (el, ok, bad = 'error', ms = 15000) => new Promise((res, rej) => {
  const t = setTimeout(() => { off(); rej(new DetectorError('Браузер надто довго читає це відео')); }, ms);
  const a = () => { off(); res(); }, b = () => { off(); rej(new DetectorError('Браузер не може відтворити це відео. Спробуйте MP4 (H.264)')); };
  const off = () => { clearTimeout(t); el.removeEventListener(ok, a); el.removeEventListener(bad, b); };
  el.addEventListener(ok, a); el.addEventListener(bad, b);
});

export async function openVideo(src) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = src;
  await once(v, 'loadeddata');
  if (!isFinite(v.duration)) {                       // recordings without a stored length
    v.currentTime = 1e7; await once(v, 'seeked'); v.currentTime = 0; await once(v, 'seeked');
  }
  return v;
}

// Frame length from the presentation times of a few consecutive frames.
async function frameStep(v) {
  if (!v.requestVideoFrameCallback) return 1 / 30;
  const times = [];
  v.currentTime = 0;
  const ok = new Promise((res) => {
    const f = (_, m) => { times.push(m.mediaTime); times.length < 9 ? v.requestVideoFrameCallback(f) : res(); };
    v.requestVideoFrameCallback(f);
    setTimeout(res, 1500);
  });
  try { await v.play(); } catch { return 1 / 30; }
  await ok; v.pause();
  const d = times.slice(1).map((t, i) => t - times[i]).filter((x) => x > 1e-3).sort((a, b) => a - b);
  return d.length ? Math.min(d[d.length >> 1], 1 / 8) : 1 / 30;
}

async function seek(v, t) {
  const p = once(v, 'seeked');
  v.currentTime = Math.min(Math.max(t, 0), Math.max(v.duration - 1e-3, 0));
  await p;
}

// The central square of the current frame as planar YCbCr 4:2:0 (video range): raw planes when the browser gives
// them, otherwise rebuilt from the RGB of a canvas.
async function currentSquare(v, canvas) {
  if (typeof VideoFrame !== 'undefined') {
    let f;
    try {
      f = new VideoFrame(v, { timestamp: 0 });
      const w = f.visibleRect.width, h = f.visibleRect.height;
      const turned = (f.rotation || 0) !== 0 || w !== v.videoWidth || h !== v.videoHeight;
      if (!turned && (f.format === 'I420' || f.format === 'NV12')) {
        const buf = new Uint8Array(f.allocationSize());
        const planes = await f.copyTo(buf);
        return cropPlanes(buf, planes, w, h, f.format === 'NV12', !!f.colorSpace?.fullRange);
      }
    } catch { /* fall through to the canvas */ } finally { f?.close(); }
  }
  const w = v.videoWidth, h = v.videoHeight, s = (Math.min(w, h) >> 1) << 1;
  canvas.width = canvas.height = s;
  const g = canvas.getContext('2d', { willReadFrequently: true });
  g.drawImage(v, (w - s) / 2, (h - s) / 2, s, s, 0, 0, s, s);
  return planesFromCanvas(g.getImageData(0, 0, s, s).data, s, h >= 720 || w >= 1280);
}

const clamp = (x) => (x < 0 ? 0 : x > 255 ? 255 : Math.round(x));

function cropPlanes(b, [Y, U, V], w, h, nv12, full) {
  const s = (Math.min(w, h) >> 1) << 1, c = s >> 1, x0 = ((w - s) >> 2) << 1, y0 = ((h - s) >> 2) << 1;
  const y = new Float32Array(s * s), cb = new Float32Array(c * c), cr = new Float32Array(c * c);
  const ky = full ? 219 / 255 : 1, oy = full ? 16 : 0, kc = full ? 224 / 255 : 1;
  for (let i = 0; i < s; i++) for (let j = 0, r = Y.offset + (i + y0) * Y.stride + x0; j < s; j++) y[i * s + j] = b[r + j] * ky + oy;
  for (let i = 0; i < c; i++) {
    const ru = U.offset + (i + (y0 >> 1)) * U.stride, rv = nv12 ? ru + 1 : V.offset + (i + (y0 >> 1)) * V.stride, k = nv12 ? 2 : 1;
    for (let j = 0; j < c; j++) {
      const o = (j + (x0 >> 1)) * k;
      cb[i * c + j] = (b[ru + o] - 128) * kc + 128; cr[i * c + j] = (b[rv + o] - 128) * kc + 128;
    }
  }
  return { side: s, y, cb, cr, exact: true };
}

// The canvas has already applied the video's own matrix (BT.709 for HD): undo it.
function planesFromCanvas(d, s, hd) {
  const [kr, kb] = hd ? [0.2126, 0.0722] : [0.299, 0.114], c = s >> 1;
  const y = new Float32Array(s * s), cb = new Float32Array(c * c), cr = new Float32Array(c * c);
  for (let i = 0; i < s; i++) for (let j = 0; j < s; j++) {
    const o = (i * s + j) * 4, r = d[o], g = d[o + 1], b = d[o + 2], l = kr * r + (1 - kr - kb) * g + kb * b, q = (i >> 1) * c + (j >> 1);
    y[i * s + j] = 16 + l * 219 / 255;
    cb[q] += (128 + 224 / 255 * (b - l) / (2 * (1 - kb))) / 4; cr[q] += (128 + 224 / 255 * (r - l) / (2 * (1 - kr))) / 4;
  }
  return { side: s, y, cb, cr, exact: false };
}

// The training pipeline (FFmpeg) first scales the YCbCr planes to at most 320 px, then converts to RGB with the BT.601
// matrix, repeating each chroma sample over its 2x2 block; BIAS is the measured offset of that conversion.
let BIAS = [0, 0, 0];
function toRgb({ side, y, cb, cr }) {
  let s = side;
  if (s > 320) { y = areaPlane(y, s, 320); cb = areaPlane(cb, s >> 1, 160); cr = areaPlane(cr, s >> 1, 160); s = 320; }
  const out = new Uint8ClampedArray(s * s * 3), c = s >> 1;
  for (let i = 0, o = 0; i < s; i++) for (let j = 0; j < s; j++, o += 3) {
    const q = (i >> 1) * c + (j >> 1), l = 1.164383 * (y[i * s + j] - 16), u = cb[q] - 128, v = cr[q] - 128;
    out[o] = clamp(l + 1.596027 * v + BIAS[0]);
    out[o + 1] = clamp(l - 0.391762 * u - 0.812968 * v + BIAS[1]);
    out[o + 2] = clamp(l + 2.017232 * u + BIAS[2]);
  }
  return { side: s, rgb: out };
}

const weightCache = new Map();
function areaWeights(from, to) {
  const key = from + '>' + to;
  if (!weightCache.has(key)) {
    const r = from / to, all = [];
    for (let i = 0; i < to; i++) {
      const lo = i * r, hi = (i + 1) * r, w = [];
      for (let j = Math.floor(lo); j < hi - 1e-9 && j < from; j++) {
        const part = Math.min(hi, j + 1) - Math.max(lo, j);
        if (part > 1e-9) w.push([j, part / r]);
      }
      all.push(w);
    }
    weightCache.set(key, all);
  }
  return weightCache.get(key);
}

function areaPlane(src, from, to) {
  const w = areaWeights(from, to), tmp = new Float32Array(from * to), out = new Float32Array(to * to);
  for (let y = 0; y < from; y++) for (let x = 0; x < to; x++) { let a = 0; for (const [j, k] of w[x]) a += k * src[y * from + j]; tmp[y * to + x] = a; }
  for (let y = 0; y < to; y++) for (let x = 0; x < to; x++) { let a = 0; for (const [j, k] of w[y]) a += k * tmp[j * to + x]; out[y * to + x] = Math.round(a); }
  return out;
}

export function areaResize(src, from, to) {           // cv2.INTER_AREA for downscaling
  const w = areaWeights(from, to), tmp = new Float32Array(from * to * 3), out = new Uint8ClampedArray(to * to * 3);
  for (let y = 0; y < from; y++) for (let x = 0; x < to; x++) {
    let a = 0, b = 0, c = 0;
    for (const [j, k] of w[x]) { const o = (y * from + j) * 3; a += k * src[o]; b += k * src[o + 1]; c += k * src[o + 2]; }
    const o = (y * to + x) * 3; tmp[o] = a; tmp[o + 1] = b; tmp[o + 2] = c;
  }
  for (let y = 0; y < to; y++) for (let x = 0; x < to; x++) {
    let a = 0, b = 0, c = 0;
    for (const [j, k] of w[y]) { const o = (j * to + x) * 3; a += k * tmp[o]; b += k * tmp[o + 1]; c += k * tmp[o + 2]; }
    const o = (y * to + x) * 3; out[o] = clamp(a); out[o + 1] = clamp(b); out[o + 2] = clamp(c);
  }
  return out;
}

function bilinearUp(src, from, to) {                   // below the training conditions; flagged to the visitor
  const out = new Uint8ClampedArray(to * to * 3), r = from / to;
  for (let y = 0; y < to; y++) {
    const fy = Math.max(0, (y + 0.5) * r - 0.5), y0 = Math.min(Math.floor(fy), from - 1), y1 = Math.min(y0 + 1, from - 1), wy = fy - y0;
    for (let x = 0; x < to; x++) {
      const fx = Math.max(0, (x + 0.5) * r - 0.5), x0 = Math.min(Math.floor(fx), from - 1), x1 = Math.min(x0 + 1, from - 1), wx = fx - x0;
      for (let c = 0; c < 3; c++) {
        const a = src[(y0 * from + x0) * 3 + c] * (1 - wx) + src[(y0 * from + x1) * 3 + c] * wx;
        const b = src[(y1 * from + x0) * 3 + c] * (1 - wx) + src[(y1 * from + x1) * 3 + c] * wx;
        out[(y * to + x) * 3 + c] = clamp(a * (1 - wy) + b * wy);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- preparation (same as the training clips)
// Black bars: a row or column belongs to the picture if its mean luma exceeds 24 in any of the sampled frames
// (FFmpeg cropdetect, limit 24); bands of at least 2 % of the side are removed on each side independently.
async function findBars(v, start, seconds) {
  const w = v.videoWidth, h = v.videoHeight, c = document.createElement('canvas'), g = c.getContext('2d', { willReadFrequently: true });
  c.width = w; c.height = h;
  const rows = new Float64Array(h), cols = new Float64Array(w), [kr, kb] = h >= 720 || w >= 1280 ? [0.2126, 0.0722] : [0.299, 0.114];
  for (let k = 0; k < 6; k++) {
    await seek(v, start + seconds * (k + 0.5) / 6);
    g.drawImage(v, 0, 0, w, h);
    const d = g.getImageData(0, 0, w, h).data, r = new Float64Array(h), q = new Float64Array(w);
    for (let y = 0, o = 0; y < h; y++) for (let x = 0; x < w; x++, o += 4) { const l = 16 + (kr * d[o] + (1 - kr - kb) * d[o + 1] + kb * d[o + 2]) * 219 / 255; r[y] += l; q[x] += l; }
    for (let y = 0; y < h; y++) rows[y] = Math.max(rows[y], r[y] / w);
    for (let x = 0; x < w; x++) cols[x] = Math.max(cols[x], q[x] / h);
  }
  const axis = (a) => {
    const n = a.length, lit = [...a.keys()].filter((i) => a[i] > 24), min = Math.max(2, Math.round(0.02 * n));
    if (!lit.length) return null;
    const lo = lit[0] >= min ? lit[0] : 0, end = n - 1 - lit.at(-1), hi = end >= min ? end : 0;
    if ((lo + hi) / n > 0.7) return null;
    const at = lo + lo % 2;
    return lo || hi ? [((n - at - hi) >> 1) << 1, at] : [n, 0];
  };
  const x = axis(cols), y = axis(rows);
  return x && y ? { w: x[0], h: y[0], x: x[1], y: y[1] } : { w, h, x: 0, y: 0 };
}

let worker = null, jobs = 0;
function runWorker(job, onProgress, timeout) {
  worker ??= new Worker(new URL('./prepare.worker.js', import.meta.url), { type: 'module' });
  const id = ++jobs, w = worker;
  return new Promise((res, rej) => {
    const stop = () => { clearTimeout(t); w.removeEventListener('message', onMessage); w.removeEventListener('error', onError); };
    const fail = (text) => { stop(); w.terminate(); if (worker === w) worker = null; rej(new Error(text)); };
    const onError = (e) => fail(e.message || 'worker');
    const onMessage = ({ data }) => {
      if (data.id !== id) return;
      if (data.progress !== undefined) onProgress?.(data.progress);
      else if (data.error) fail(data.error);
      else { stop(); res(data.result); }
    };
    const t = setTimeout(() => fail('timeout'), timeout);
    w.addEventListener('message', onMessage); w.addEventListener('error', onError);
    w.postMessage({ id, ...job });
  });
}

/** The prepared clip (Blob) of the central `seconds` of the video. */
export async function prepare(blob, { seconds = 4, onProgress, timeout = 120000 } = {}) {
  const u = URL.createObjectURL(blob);
  try {
    const v = await openVideo(u), w = v.videoWidth, h = v.videoHeight;
    if (v.duration < WINDOW / FPS - 1e-3) throw new DetectorError(`Відео закоротке: потрібно щонайменше 2 секунди, а тут ${v.duration.toFixed(1).replace('.', ',')}`);
    const take = Math.min(v.duration, seconds), start = (v.duration - take) / 2, box = await findBars(v, start, take);
    const side = (Math.min(box.w, box.h) >> 1) << 1, parts = [];
    if (box.w !== w || box.h !== h) parts.push(`crop=${box.w}:${box.h}:${box.x}:${box.y}`);
    parts.push(`crop=${side}:${side}`);
    if (side > 320) parts.push('scale=320:320:flags=area');
    parts.push('setsar=1');
    const job = { file: blob, start, seconds: take, filter: parts.join(',') };
    let clip;
    try { clip = await runWorker(job, onProgress, timeout); } catch (e) {
      if (e.message === 'timeout') throw e;
      clip = await runWorker(job, onProgress, timeout);          // a fresh FFmpeg instance recovers from a crashed one
    }
    return { clip, duration: v.duration, start, side };
  } finally { URL.revokeObjectURL(u); }
}

/** n frames on the 8-fps grid, centred in the video; each {side, rgb (224x224x3), exact}. */
export async function sampleFrames(v, n, onFrame) {
  const need = n / FPS;
  if (v.duration < need - 1e-3) throw new DetectorError(`Відео закоротке: потрібно щонайменше 2 секунди, а тут ${v.duration.toFixed(1)}`);
  const step = await frameStep(v), start = Math.max(0, (v.duration - need) / 2), canvas = document.createElement('canvas'), out = [];
  for (let k = 0; k < n; k++) {
    // the frame NEAREST to the grid point is the one on screen half a frame later
    await seek(v, start + k / FPS + step / 2 - 1e-4);
    const q = await currentSquare(v, canvas);
    let { side, rgb } = toRgb(q);
    if (side > SIDE) { rgb = areaResize(rgb, side, SIDE); side = SIDE; }
    if (side < SIDE) rgb = bilinearUp(rgb, side, SIDE);
    out.push({ rgb, exact: q.exact, small: q.side < SIDE, time: start + k / FPS });
    await onFrame?.(out[k], k);
  }
  return out;
}

// ---------------------------------------------------------------- features and classifier
const sum = (a) => a.reduce((x, y) => x + y, 0), mean = (a) => sum(a) / a.length;
const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const norm = (a) => Math.sqrt(dot(a, a)), sub = (a, b) => Float64Array.from(a, (x, i) => x - b[i]);

export function trajectory(e) {                        // same 11 statistics and order as stvd.fast.vectors
  const steps = e.slice(1).map((v, i) => sub(v, e[i])), norms = steps.map(norm);
  const unit = e.map((v) => { const n = norm(v) + 1e-12; return v.map((x) => x / n); });
  const cos = unit.slice(1).map((v, i) => 1 - dot(v, unit[i]));
  const su = steps.map((s, i) => s.map((x) => x / (norms[i] + 1e-12)));
  const curv = su.slice(1).map((v, i) => Math.acos(Math.max(-1, Math.min(1, dot(v, su[i])))));
  const acc = steps.slice(1).map((v, i) => norm(sub(v, steps[i])));
  const straight = norm(sub(e[e.length - 1], e[0])) / (sum(norms) + 1e-12);
  return { features: [mean(norms), std(norms), Math.max(...norms), mean(cos), std(cos), Math.max(...cos), mean(curv), std(curv), mean(acc), std(acc), straight], norms };
}

export class Detector {
  constructor(session, lite, provider) {
    this.session = session; this.lite = lite; this.provider = provider; this.threshold = lite.threshold_logit;
    BIAS = lite.decode_bias_rgb;
  }

  async embed(frame) {
    const n = SIDE * SIDE, x = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = frame.rgb[i * 3 + c] / 255;
    const r = await this.session.run({ image: new ort.Tensor('float32', x, [1, 3, SIDE, SIDE]) });
    const t = Float64Array.from(r.tokens.data);
    if (!t.some((v) => v !== 0)) throw new DetectorError('Модель повернула порожній результат');
    return t;
  }

  score(tokens) {                                      // 16 token vectors -> logit and its two parts
    const { coef, mean: mu, scale, intercept } = this.lite;
    let i = 0, look = 0, path = 0, steps = [];
    const term = (x) => { const v = coef[i] * (x - mu[i]) / scale[i]; i++; return v; };
    for (let l = 0; l < 3; l++) {
      const e = tokens.map((t) => t.subarray(l * WIDTH, (l + 1) * WIDTH)), m = new Float64Array(WIDTH), s = new Float64Array(WIDTH);
      for (const v of e) for (let j = 0; j < WIDTH; j++) m[j] += v[j] / e.length;
      for (const v of e) for (let j = 0; j < WIDTH; j++) s[j] += (v[j] - m[j]) ** 2 / e.length;
      for (let j = 0; j < WIDTH; j++) look += term(m[j]);
      for (let j = 0; j < WIDTH; j++) look += term(Math.sqrt(s[j]));
      const t = trajectory(e);
      for (const f of t.features) path += term(f);
      if (l === 1) steps = t.norms;
    }
    const logit = look + path + intercept;
    return { logit, look, path, steps, probability: 1 / (1 + Math.exp(-logit)), generated: logit >= this.threshold };
  }

  /** Decision on the central 2 seconds of a video (Blob). Callbacks report the preparation, frames and encoding. */
  async analyze(blob, { onPrepare, onFrame, onEncoded, prepared = false } = {}) {
    const t0 = performance.now();
    let clip = blob, info = {}, rough = false;
    if (!prepared) {
      try { info = await prepare(blob, { onProgress: onPrepare }); clip = info.clip; } catch (e) {
        if (e instanceof DetectorError) throw e;
        console.warn('preparation failed, using the original video:', e.message); rough = true;
      }
    }
    const u = URL.createObjectURL(clip);
    try {
      const v = await openVideo(u), frames = await sampleFrames(v, WINDOW, onFrame), tokens = [];
      for (const f of frames) { tokens.push(await this.embed(f)); await onEncoded?.(tokens.length); await new Promise((r) => setTimeout(r)); }
      return { ...this.score(tokens), frames, duration: info.duration ?? v.duration, rough, exact: frames.every((f) => f.exact), small: frames.some((f) => f.small), seconds: (performance.now() - t0) / 1000 };
    } finally { URL.revokeObjectURL(u); }
  }

  /** Scores of 2-second windows with a 1-second step over up to maxSeconds in the middle of the video. */
  async timeline(blob, { maxSeconds = 30, onProgress } = {}) {
    const info = await prepare(blob, { seconds: maxSeconds, timeout: 300000, onProgress: (p) => onProgress?.('prepare', p) }), u = URL.createObjectURL(info.clip);
    try {
      const v = await openVideo(u), n = Math.floor(Math.min(v.duration, maxSeconds) * FPS + 1e-6), frames = await sampleFrames(v, n, (_, k) => onProgress?.('frames', k / n / 2)), tokens = [];
      for (const f of frames) { tokens.push(await this.embed(f)); onProgress?.('frames', 0.5 + tokens.length / n / 2); await new Promise((r) => setTimeout(r)); }
      const out = [];
      for (let a = 0; a + WINDOW <= n; a += FPS) out.push({ time: info.start + frames[a].time + 1, logit: this.score(tokens.slice(a, a + WINDOW)).logit });
      return out;
    } finally { URL.revokeObjectURL(u); }
  }
}

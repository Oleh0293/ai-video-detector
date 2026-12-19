import { loadDetector, DetectorError, SIDE } from './detector.js';

const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js';
const $ = (id) => document.getElementById(id);
const pct = (x) => Math.round(100 * x) + ' %', dec = (x, k = 1) => x.toFixed(k).replace('.', ',');

const SAMPLES = [
  { id: 'lion', name: 'Лев', truth: 'створив Kling 1.5' },
  { id: 'coffee', name: 'Кава', truth: 'створив Gen-3' },
  { id: 'rabbit', name: 'Кролик', truth: 'справжнє' },
  { id: 'crocodile', name: 'Крокодил', truth: 'справжнє' },
  { id: 'eagle', name: 'Орел', truth: 'створив Kling, модель помиляється' },
];
// share of generated videos found by ST-Fuse-Lite (results/tables/final_p2.csv, final_p5.csv)
const GENERATORS = [['Gen-3', 99.7], ['Gen-2', 99.0], ['Kling 1.5', 98.1], ['LaVie', 94.7], ['Sora', 78.6], ['Kling', 78.1], ['Veo 3*', 72.0], ['HunyuanVideo*', 43.0], ['Sora 2*', 28.0]];

let detector = null, loading = null, busy = false, current = { name: 'Лев', url: 'samples/lion.mp4', sample: true }, owned = null;

// ---------------------------------------------------------------- static parts
for (const s of SAMPLES) {
  const b = document.createElement('button'), img = new Image(), name = document.createElement('b'), t = document.createElement('span');
  b.type = 'button'; b.id = 'sample-' + s.id; b.setAttribute('aria-pressed', s.id === 'lion');
  img.src = `samples/${s.id}.jpg`; img.alt = ''; name.textContent = s.name; t.textContent = s.truth;
  b.append(img, name, t); b.onclick = () => choose({ name: s.name, url: `samples/${s.id}.mp4`, sample: true }, s.id); $('samples').append(b);
}
for (const [name, v] of GENERATORS) {
  const r = document.createElement('div'), n = document.createElement('span'), box = document.createElement('div'), i = document.createElement('i'), val = document.createElement('b');
  r.className = 'gen'; n.textContent = name; i.style.width = v + '%'; if (v < 60) i.className = 'lo'; val.textContent = dec(v) + ' %';
  box.append(i); r.append(n, box, val); $('gens').append(r);
}

// ---------------------------------------------------------------- drawing
function showFrames(frames) {
  $('frames').replaceChildren(...frames.map((f) => {
    const c = document.createElement('canvas'), g = c.getContext('2d'), d = g.createImageData(SIDE, SIDE);
    c.width = c.height = SIDE;
    for (let i = 0, o = 0; o < f.rgb.length; i += 4, o += 3) { d.data[i] = f.rgb[o]; d.data[i + 1] = f.rgb[o + 1]; d.data[i + 2] = f.rgb[o + 2]; d.data[i + 3] = 255; }
    g.putImageData(d, 0, 0);
    return c;
  }));
}

function showResult(r, state) {
  $('verdict').textContent = r.generated ? 'Схоже на згенероване' : 'Схоже на справжнє';
  $('verdict').className = 'verdict ' + (r.generated ? 'isfake' : 'isreal');
  $('state').textContent = state;
  $('fill').style.width = Math.max(2, 100 * r.probability) + '%';
  $('fill').style.background = r.generated ? 'var(--fakeFill)' : 'var(--realFill)';
  const top = Math.max(...r.steps);
  $('bars').replaceChildren(...r.steps.map((s) => { const i = document.createElement('i'); i.style.height = 100 * s / top + '%'; return i; }));
  const all = Math.abs(r.look) + Math.abs(r.path) + 1e-9;
  $('parts').replaceChildren(...[['Вигляд кадрів', r.look], ['Зміни в часі', r.path]].map(([name, v]) => {
    const p = document.createElement('div'), n = document.createElement('span'), t = document.createElement('div'), i = document.createElement('i'), b = document.createElement('b');
    p.className = 'part'; n.textContent = name; i.style.width = 100 * Math.abs(v) / all + '%'; b.textContent = pct(Math.abs(v) / all); t.append(i); p.append(n, t, b); return p;
  }));
  const w = [];
  if (Math.abs(r.logit - r.threshold) < 0.8) w.push('Оцінка близька до межі, покладатися на неї не варто.');
  if (r.rough) w.push('Цей браузер не зміг підготувати відео так, як у дослідах, тому оцінка може бути завищена. Спробуйте Chrome або Edge на комп’ютері.');
  if (r.small) w.push('Відео менше за 224 пікселі, тож результат ненадійний.');
  if (r.exact === false && !r.rough) w.push('Цей браузер віддає кадри вже обробленими, тому оцінка може трохи відрізнятися. Точніше буде в Chrome або Edge.');
  $('warn').hidden = !w.length; $('warn').textContent = w.join(' ');
}

function drawTimeline(points, threshold) {
  const svg = $('timeline'), W = svg.clientWidth, H = 170, L = 8, R = 8, B = 28, T = 12;
  const ys = points.map((p) => p.logit), lo = Math.min(...ys, threshold) - 1, hi = Math.max(...ys, threshold) + 1;
  const x = (i) => points.length < 2 ? W / 2 : L + 8 + i * (W - L - R - 16) / (points.length - 1), y = (v) => T + (hi - v) * (H - T - B) / (hi - lo);
  const el = (n, a, t) => { const e = document.createElementNS('http://www.w3.org/2000/svg', n); for (const k in a) e.setAttribute(k, a[k]); if (t) e.textContent = t; return e; };
  svg.replaceChildren(
    el('line', { x1: L, x2: W - R, y1: y(threshold), y2: y(threshold), stroke: '#F6F7F9', 'stroke-width': 2, 'stroke-dasharray': '6 6' }),
    el('polyline', { points: points.map((p, i) => x(i) + ',' + y(p.logit)).join(' '), fill: 'none', stroke: '#5A6C92', 'stroke-width': 2 }),
    ...points.map((p, i) => el('circle', { cx: x(i), cy: y(p.logit), r: 6, fill: p.logit >= threshold ? '#FF9D5C' : '#8CC1F5' })),
    el('text', { x: L, y: H - 6, fill: '#C6D2E4', 'font-size': 14 }, dec(points[0].time, 0) + ' с'),
    el('text', { x: W - R, y: H - 6, fill: '#C6D2E4', 'font-size': 14, 'text-anchor': 'end' }, dec(points.at(-1).time, 0) + ' с'));
  const up = points.filter((p) => p.logit >= threshold).length;
  $('timenote').textContent = `Вище межі ${up} з ${points.length} відрізків. Пунктир: межа. Рішення вгорі прийнято за серединою відео.`;
}

// ---------------------------------------------------------------- running
function working(title, text, share) {
  $('verdict').textContent = title; $('verdict').className = 'verdict'; $('state').textContent = text;
  $('fill').style.background = '#8CC1F5'; $('fill').style.width = 100 * share + '%';
}
function lock(on) {
  busy = on;
  $('pick').classList.toggle('off', on); $('file').disabled = on; $('whole').disabled = on;
  for (const b of $('samples').children) b.disabled = on;
  for (const id of ['cut', 'cutlabel']) $(id).hidden = on;
  for (const s of document.querySelectorAll('.marks span')) s.style.visibility = on ? 'hidden' : '';
}

async function ready() {
  if (detector) return detector;
  loading ??= (async () => {
    if (!window.ort) await new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = ORT; s.onload = res; s.onerror = () => rej(new DetectorError('Не вдалося завантажити бібліотеку для запуску моделі. Перевірте інтернет і оновіть сторінку'));
      document.head.append(s);
    });
    return loadDetector('model/', { onProgress: (p) => working('Завантажую модель', p < 1 ? `${Math.round(144 * p)} зі 144 МБ, лише перший раз` : 'Готую до роботи', p) });
  })();
  try { detector = await loading; } catch (e) { loading = null; throw e; }
  $('note').textContent = detector.provider === 'webgpu' ? 'Модель завантажена й рахує на вашій відеокарті.' : 'Модель завантажена. Відеокарта недоступна, тому рахує процесор: перевірка триває близько 15 секунд.';
  return detector;
}

async function run() {
  if (busy) return;
  lock(true); $('timebox').hidden = true; $('whole').hidden = true; $('warn').hidden = true;
  const job = current;
  try {
    const d = await ready(), slow = d.provider !== 'webgpu';
    // the samples are clips of the thesis data set: already prepared
    working(job.sample ? 'Дивлюся відео' : 'Готую відео', job.sample ? 'Беру 16 кадрів' : 'Обрізаю, зменшую і стискаю так само, як у дослідах', 0.02);
    const blob = job.file ?? await fetch(job.url).then((x) => x.blob()), base = job.sample ? 0 : slow ? 0.3 : 0.6, part = slow ? 0.1 : (1 - base) / 2;
    const r = await d.analyze(blob, {
      prepared: job.sample,
      onPrepare: (p) => working('Готую відео', 'Обрізаю, зменшую і стискаю так само, як у дослідах', base * p),
      onFrame: (_, k) => working('Дивлюся відео', `Кадр ${k + 1} з 16`, base + part * (k + 1) / 16),
      onEncoded: (k) => working('Аналізую кадри', `Кадр ${k} з 16`, base + part + (1 - base - part) * k / 16),
    });
    showFrames(r.frames);
    showResult({ ...r, threshold: d.threshold }, `${job.name}: оцінка ${pct(r.probability)}. Перевірено за ${dec(r.seconds)} с.`);
    $('whole').hidden = job.sample || r.duration < 3;
    window.lastResult = { logit: r.logit, look: r.look, path: r.path, steps: r.steps, probability: r.probability, generated: r.generated, seconds: r.seconds };
  } catch (e) {
    $('verdict').textContent = 'Не вийшло перевірити'; $('verdict').className = 'verdict';
    $('state').textContent = e instanceof DetectorError ? e.message : 'Сталася помилка: ' + e.message;
    $('fill').style.width = 0; if (!(e instanceof DetectorError)) console.error(e);
  } finally { lock(false); }
}

function choose(job, sample) {
  if (busy) return;
  if (owned) { URL.revokeObjectURL(owned); owned = null; }
  current = job;
  const v = $('player'); v.removeAttribute('poster'); v.src = job.url; v.play().catch(() => {});
  for (const b of $('samples').children) b.setAttribute('aria-pressed', b.id === 'sample-' + sample);
  run();
}
function take(file) {
  if (!file || busy) return;
  if (file.type && !file.type.startsWith('video/')) { $('state').textContent = 'Це не відео. Потрібен файл MP4, MOV або WebM.'; return; }
  const url = URL.createObjectURL(file), name = file.name.length > 40 ? file.name.slice(0, 37) + '…' : file.name;
  choose({ name, url, file }, null); owned = url;
}
$('file').onchange = (e) => { take(e.target.files[0]); e.target.value = ''; };
for (const t of ['dragenter', 'dragover']) addEventListener(t, (e) => { e.preventDefault(); $('stage').classList.add('over'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('stage').classList.remove('over'); });
addEventListener('drop', (e) => { e.preventDefault(); $('stage').classList.remove('over'); take(e.dataTransfer.files[0]); });

$('whole').onclick = async () => {
  if (busy) return;
  const keep = ['verdict', 'state'].map((id) => [id, $(id).textContent, $(id).className]), fill = $('fill').style.cssText;
  lock(true);
  try {
    const pts = await detector.timeline(current.file, { onProgress: (stage, p) => working(stage === 'prepare' ? 'Готую все відео' : 'Перевіряю все відео', pct(p), p) });
    $('timebox').hidden = false; drawTimeline(pts, detector.threshold); window.lastTimeline = pts;
  } catch (e) { $('timebox').hidden = false; $('timenote').textContent = e.message; } finally {
    for (const [id, t, c] of keep) { $(id).textContent = t; $(id).className = c; }
    $('fill').style.cssText = fill; lock(false);
  }
};

// ---------------------------------------------------------------- first view: a result computed in advance by this same page
const first = await fetch('samples/first.json').then((r) => r.ok ? r.json() : null).catch(() => null);
if (first && !busy) {
  showResult(first, `Приклад «Лев»: оцінка ${pct(first.probability)}. Пораховано заздалегідь цією самою моделлю.`);
  const img = new Image(); img.src = 'samples/first.jpg'; img.alt = '16 кадрів із прикладу з левом'; $('frames').replaceChildren(img);
}

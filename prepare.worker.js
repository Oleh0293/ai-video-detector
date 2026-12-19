// Prepares a video exactly as the training clips were prepared (stvd/data/mezzanine.py): central segment, bars removed,
// central square, area downscale to at most 320 px, one x264 CRF 16 encode. Runs FFmpeg compiled to WebAssembly.
import createFFmpegCore from './vendor/ffmpeg-core.js';

let core = null;
const url = (f) => new URL('./vendor/' + f, import.meta.url).href;

async function load() {
  core ??= await createFFmpegCore({ mainScriptUrlOrBlob: `${url('ffmpeg-core.js')}#${btoa(JSON.stringify({ wasmURL: url('ffmpeg-core.wasm'), workerURL: '' }))}` });
  return core;
}

onmessage = async ({ data: { id, file, start, seconds, filter } }) => {
  let log = '';
  try {
    const m = await load();
    m.setLogger(({ message }) => {
      log = (log + '\n' + message).slice(-1500);
      const t = /time=\s*(-?)(\d+):(\d+):([\d.]+)/.exec(message);
      if (t && !t[1]) postMessage({ id, progress: Math.min(1, (t[2] * 3600 + t[3] * 60 + +t[4]) / seconds) });
    });
    try { m.FS.mkdir('/in'); } catch { /* exists */ }
    m.FS.mount(m.FS.filesystems.WORKERFS, { blobs: [{ name: 'video', data: file }] }, '/in');
    try {
      m.setTimeout(-1);
      m.exec('-nostdin', '-y', '-ss', start.toFixed(3), '-t', seconds.toFixed(3), '-i', '/in/video', '-map', '0:v:0', '-an', '-sn', '-dn', '-vf', filter,
        '-c:v', 'libx264', '-crf', '16', '-preset', 'faster', '-pix_fmt', 'yuv420p', '-map_metadata', '-1', '-movflags', '+faststart', '/out.mp4');
      const code = m.ret; m.reset();
      if (code !== 0) throw new Error('FFmpeg: ' + log.split('\n').slice(-3).join(' '));
      const out = m.FS.readFile('/out.mp4'); m.FS.unlink('/out.mp4');
      postMessage({ id, result: new Blob([out], { type: 'video/mp4' }) });
    } finally { m.FS.unmount('/in'); }
  } catch (e) { core = null; postMessage({ id, error: String(e?.message || e) }); }
};

// On-device speech engine for On Camera Coach.
// Whisper tiny.en (word timestamps) running in WebAssembly. Nothing leaves the phone for transcription.
const BASE = new URL("./", import.meta.url).href;
let pipePromise = null;
export function loadEngine(onProgress) {
  if (pipePromise) return pipePromise;
  pipePromise = (async () => {
    const ort = await import(BASE + "ort/ort.wasm.bundle.min.mjs");
    ort.env.wasm.wasmPaths = BASE + "ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const T = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.web.min.js");
    const env = T.env;
    env.allowRemoteModels = false;
    env.allowLocalModels = true;
    env.localModelPath = "./models/";
    try { env.backends.onnx.wasm.wasmPaths = BASE + "ort/"; env.backends.onnx.wasm.numThreads = 1; } catch (e) {}
    const files = {};
    const pipe = await T.pipeline("automatic-speech-recognition", "whisper", {
      device: "wasm",
      dtype: {encoder_model: "q8", decoder_model_merged: "q8"},
      progress_callback: (p) => {
        if (!onProgress) return;
        if (p.status === "progress" && p.file) { files[p.file] = {l: p.loaded || 0, t: p.total || 0}; }
        const v = Object.values(files); const l = v.reduce((a, b) => a + b.l, 0), t = v.reduce((a, b) => a + b.t, 0);
        onProgress(t ? Math.min(0.99, l / t) : 0, p.status);
      }
    });
    if (onProgress) onProgress(1, "ready");
    return pipe;
  })();
  pipePromise.catch(() => { pipePromise = null; });
  return pipePromise;
}

// Decode any audio/video file to 16kHz mono Float32Array (+ original for energy analysis).
export async function decodeFile(file) {
  const buf = await file.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  const ab = await new Promise((res, rej) => { const p = ac.decodeAudioData(buf, res, rej); if (p && p.then) p.then(res, rej); });
  try { ac.close(); } catch (e) {}
  // mix to mono, then linear resample to 16k (works on every Safari version)
  const chs = ab.numberOfChannels, n = ab.length, mono = new Float32Array(n);
  for (let c = 0; c < chs; c++) { const d = ab.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += d[i] / chs; }
  const ratio = ab.sampleRate / 16000, outLen = Math.floor(n / ratio), pcm = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) { const x = i * ratio, i0 = Math.floor(x), f = x - i0; pcm[i] = mono[i0] * (1 - f) + (mono[i0 + 1] || 0) * f; }
  return {pcm, duration: ab.duration};
}

export async function transcribe(pcm, onProgress) {
  const pipe = await loadEngine(onProgress);
  const res = await pipe(pcm, {return_timestamps: "word", chunk_length_s: 30, stride_length_s: 5});
  const words = (res.chunks || []).map(c => ({w: (c.text || "").trim(), s: c.timestamp[0], e: c.timestamp[1] ?? c.timestamp[0] + 0.3})).filter(x => x.w);
  return {text: (res.text || "").trim(), words};
}

// Energy envelope at 20ms frames on 16k audio.
export function envelope(pcm) {
  const win = 320, env = [];
  for (let i = 0; i + win <= pcm.length; i += win) { let s = 0; for (let j = i; j < i + win; j++) s += pcm[j] * pcm[j]; env.push(Math.sqrt(s / win)); }
  const sorted = [...env].sort((a, b) => a - b);
  const noise = sorted[Math.floor(sorted.length * 0.1)] || 0, peak = sorted[Math.floor(sorted.length * 0.95)] || 0.01;
  const th = noise + (peak - noise) * 0.15;
  return {env, th, step: 0.02};
}

// Full analysis: phrases with WPM, pauses, likely um/uh sounds (voice with no words on it), energy variety.
export function analyze(pcm, duration, tr) {
  const {env, th, step} = envelope(pcm);
  const voiced = env.map(v => v > th);
  const words = tr.words;
  // phrases: split on gap > 0.45s or sentence punctuation
  const phrases = []; let cur = null;
  words.forEach((w, i) => {
    const gap = cur ? w.s - cur.e : 0;
    if (!cur || gap > 0.45) { if (cur) phrases.push(cur); cur = {s: w.s, e: w.e, words: [], gapBefore: gap}; }
    cur.words.push(w.w); cur.e = w.e;
    if (/[.!?]$/.test(w.w) && words[i + 1] && words[i + 1].s - w.e > 0.25) { phrases.push(cur); cur = null; }
  });
  if (cur) phrases.push(cur);
  phrases.forEach(p => { const d = Math.max(0.3, p.e - p.s); p.text = p.words.join(" "); p.n = p.words.length; p.wpm = Math.round(p.n / d * 60); });
  const speakSecs = phrases.reduce((a, p) => a + (p.e - p.s), 0);
  const wpm = speakSecs > 1 ? Math.round(words.length / speakSecs * 60) : 0;
  const firstWord = words.length ? words[0].s : duration;
  // pauses between words
  const pauses = [];
  for (let i = 1; i < words.length; i++) { const g = words[i].s - words[i - 1].e; if (g > 0.7) pauses.push({at: words[i - 1].e, len: g, before: words[i].w}); }
  // hesitation sounds: voiced runs not covered by any word
  const covered = new Uint8Array(env.length);
  words.forEach(w => { for (let f = Math.floor(w.s / step); f <= Math.ceil(w.e / step) && f < env.length; f++) covered[f] = 1; });
  const hes = []; let run = 0, cov = 0, start = 0;
  for (let f = 0; f <= env.length; f++) {
    if (f < env.length && voiced[f]) { if (!run) start = f; run++; cov += covered[f]; }
    else if (run) { const d = run * step; if (d >= 0.25 && d <= 1.5 && cov / run < 0.2 && start * step > firstWord) hes.push({at: start * step, len: d}); run = 0; cov = 0; }
  }
  // energy variety (dB std on voiced frames)
  const vv = env.filter((v, i) => voiced[i]).map(v => 20 * Math.log10(v + 1e-6));
  const mean = vv.reduce((a, b) => a + b, 0) / Math.max(1, vv.length);
  const sd = Math.sqrt(vv.reduce((a, b) => a + (b - mean) * (b - mean), 0) / Math.max(1, vv.length));
  // waveform bars
  const N = 64, bars = []; const per = Math.max(1, Math.floor(env.length / N));
  const mx = Math.max(...env, 1e-6);
  for (let i = 0; i < N; i++) { let m = 0; for (let j = i * per; j < (i + 1) * per && j < env.length; j++) m = Math.max(m, env[j]); bars.push(Math.min(1, m / mx)); }
  return {duration, wpm, firstWord, pauses, hesitations: hes, variety: Math.max(0, Math.min(100, Math.round(sd * 9))), phrases, bars, words: words.length, text: tr.text};
}

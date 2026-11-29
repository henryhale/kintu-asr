// Kintu ASR in plain JavaScript: Whisper log-mel features, the Whisper-tiny encoder + CTC head
// read from a GGUF file, long-audio windows and greedy CTC decoding. No dependencies; runs in
// browsers, web workers and Node. Mirrors src/kintu_asr (audio.py, decoding.py, inference.py);
// keep the two alike.

export const SAMPLING_RATE = 16000;
export const N_FFT = 400;
export const HOP = 160;
export const N_MELS = 80;
export const INPUT_FRAMES = 3000;
export const OUTPUT_FRAMES = 1500;
export const MAX_SAMPLES = 30 * SAMPLING_RATE;
export const SAMPLES_PER_FRAME = 2 * HOP;   // one encoder frame = 20 ms

// encoder frames that hold real audio; the rest of the 1500 is padding
export function validFrames(samples) {
  return Math.min(OUTPUT_FRAMES, (Math.min(INPUT_FRAMES, Math.floor(samples / HOP) + 1) + 1) >> 1);
}

// features: the same numbers as the transformers whisper feature extractor

// slaney-scale triangular filters, (201 frequencies, 80 mels) row-major, as librosa / transformers
export function melFilters(bins = N_FFT / 2 + 1, mels = N_MELS, rate = SAMPLING_RATE) {
  const logStep = 27 / Math.log(6.4);
  const toMel = (hz) => (hz < 1000 ? (3 * hz) / 200 : 15 + Math.log(hz / 1000) * logStep);
  const toHz = (mel) => (mel < 15 ? (200 * mel) / 3 : 1000 * Math.exp((mel - 15) / logStep));
  const top = toMel(rate / 2);
  const edges = Float64Array.from({ length: mels + 2 }, (_, i) => toHz((top * i) / (mels + 1)));
  const out = new Float64Array(bins * mels);
  for (let k = 0; k < bins; k++) {
    const hz = ((rate / 2) * k) / (bins - 1);
    for (let m = 0; m < mels; m++) {
      const down = (hz - edges[m]) / (edges[m + 1] - edges[m]);
      const up = (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1]);
      out[k * mels + m] = Math.max(0, Math.min(down, up)) * (2 / (edges[m + 2] - edges[m]));
    }
  }
  return out;
}

// a mixed-radix fft for any size made of small prime factors (400 = 2^4 * 5^2)
function planFFT(n) {
  const factors = [];
  for (let m = n, p = 2; m > 1;) {
    if (m % p === 0) { factors.push(p); m /= p; } else p++;
  }
  const cos = Float64Array.from({ length: n }, (_, k) => Math.cos((2 * Math.PI * k) / n));
  const sin = Float64Array.from({ length: n }, (_, k) => -Math.sin((2 * Math.PI * k) / n));
  const sr = new Float64Array(Math.max(...factors)), si = new Float64Array(sr.length);
  const step = (re, im, from, stride, size, outRe, outIm, at, level) => {
    if (size === 1) { outRe[at] = re[from]; outIm[at] = im[from]; return; }
    const p = factors[level], m = size / p, scale = n / size;
    for (let j = 0; j < p; j++) step(re, im, from + j * stride, stride * p, m, outRe, outIm, at + j * m, level + 1);
    for (let k = 0; k < m; k++) {
      for (let j = 0; j < p; j++) { sr[j] = outRe[at + j * m + k]; si[j] = outIm[at + j * m + k]; }
      for (let q = 0; q < p; q++) {
        let a = 0, b = 0;
        for (let j = 0; j < p; j++) {
          const w = ((j * (k + q * m)) % size) * scale, c = cos[w], s = sin[w];
          a += sr[j] * c - si[j] * s;
          b += sr[j] * s + si[j] * c;
        }
        outRe[at + k + q * m] = a;
        outIm[at + k + q * m] = b;
      }
    }
  };
  const zeros = new Float64Array(n);
  return (re, outRe, outIm) => step(re, zeros, 0, 1, n, outRe, outIm, 0, 0);
}

let BANDS = null, FFT = null;

// each mel filter as its nonzero frequency range and weights
function melBands() {
  const filters = melFilters(), bins = N_FFT / 2 + 1;
  return Array.from({ length: N_MELS }, (_, m) => {
    let lo = 0, hi = bins;
    while (lo < bins && filters[lo * N_MELS + m] === 0) lo++;
    while (hi > lo && filters[(hi - 1) * N_MELS + m] === 0) hi--;
    return { lo, weights: Float64Array.from({ length: hi - lo }, (_, k) => filters[(lo + k) * N_MELS + m]) };
  });
}

// 16 kHz mono audio (only the first 30 s is used) -> (80, 3000) log-mels, row-major
export function logMel(audio) {
  BANDS ||= melBands();
  FFT ||= planFFT(N_FFT);
  const bins = N_FFT / 2 + 1, half = N_FFT / 2;
  const signal = new Float64Array(MAX_SAMPLES);   // zero-padded to 30 s
  signal.set(audio.subarray(0, MAX_SAMPLES));
  const sample = (i) => signal[i < 0 ? -i : i >= MAX_SAMPLES ? 2 * MAX_SAMPLES - 2 - i : i];   // reflect padding
  const window = Float64Array.from({ length: N_FFT }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT));
  const frame = new Float64Array(N_FFT), re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
  const power = new Float64Array(bins);
  const out = new Float32Array(N_MELS * INPUT_FRAMES);
  let top = -Infinity;
  for (let f = 0; f < INPUT_FRAMES; f++) {
    for (let n = 0; n < N_FFT; n++) frame[n] = sample(f * HOP + n - half) * window[n];
    FFT(frame, re, im);
    for (let k = 0; k < bins; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < N_MELS; m++) {
      const { lo, weights } = BANDS[m];
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * power[lo + k];
      const value = Math.log10(Math.max(sum, 1e-10));
      out[m * INPUT_FRAMES + f] = value;
      if (value > top) top = value;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = (Math.max(out[i], top - 8) + 4) / 4;
  return out;
}

// decoding and long audio

export function ctcCollapse(ids, vocab, blank = 0) {
  let text = "", prev = blank;
  for (const i of ids) {
    if (i !== prev && i !== blank) text += vocab[i];
    prev = i;
  }
  return text.split(/\s+/).filter(Boolean).join(" ");
}

// [start sample, first kept frame, end kept frame] per window, as Transcriber.windows in inference.py
export function windows(samples, chunk, stride) {
  const out = [];
  for (let start = 0; ; start += chunk - 2 * stride) {
    const last = start + chunk >= samples;
    const lo = start === 0 ? 0 : stride / SAMPLES_PER_FRAME;
    const hi = last ? validFrames(Math.min(chunk, samples - start)) : (chunk - stride) / SAMPLES_PER_FRAME;
    out.push([start, lo, hi]);
    if (last) return out;
  }
}

// audio of any length -> text. predict: (80*3000 features) -> (1500*vocab logits), sync or async.
// onWindow(index, total, textSoFar) is called after each window.
export async function transcribe(audio, predict, vocab, { chunkSec = 30, strideSec = 4, onWindow } = {}) {
  if (!audio.length) return "";
  const f = SAMPLES_PER_FRAME;
  const chunk = Math.floor((chunkSec * SAMPLING_RATE) / f) * f;
  const stride = Math.floor((strideSec * SAMPLING_RATE) / f) * f;
  const size = vocab.length, ids = [], list = windows(audio.length, chunk, stride);
  for (let w = 0; w < list.length; w++) {
    const [start, lo, hi] = list[w];
    const logits = await predict(logMel(audio.subarray(start, start + chunk)));
    for (let t = lo; t < hi; t++) {
      let best = 0;
      for (let v = 1; v < size; v++) if (logits[t * size + v] > logits[t * size + best]) best = v;
      ids.push(best);
    }
    if (onWindow) onWindow(w, list.length, ctcCollapse(ids, vocab));
  }
  return ctcCollapse(ids, vocab);
}

// gguf

export function readGGUF(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer), decoder = new TextDecoder();
  let at = 0;
  const u32 = () => ((at += 4), view.getUint32(at - 4, true));
  const u64 = () => ((at += 8), Number(view.getBigUint64(at - 8, true)));
  const string = () => { const size = u64(); at += size; return decoder.decode(bytes.subarray(at - size, at)); };
  const scalars = { 0: [1, "getUint8"], 1: [1, "getInt8"], 2: [2, "getUint16"], 3: [2, "getInt16"], 4: [4, "getUint32"],
                    5: [4, "getInt32"], 6: [4, "getFloat32"], 7: [1, "getUint8"], 10: [8, "getBigUint64"],
                    11: [8, "getBigInt64"], 12: [8, "getFloat64"] };
  const value = (type) => {
    if (type === 8) return string();
    if (type === 9) { const inner = u32(), count = u64(); return Array.from({ length: count }, () => value(inner)); }
    const [size, read] = scalars[type];
    at += size;
    return Number(view[read](at - size, true));
  };
  if (u32() !== 0x46554747) throw new Error("not a GGUF file");
  u32();   // version
  const tensorCount = u64(), keyCount = u64(), meta = {}, list = [];
  for (let i = 0; i < keyCount; i++) { const key = string(); meta[key] = value(u32()); }
  for (let i = 0; i < tensorCount; i++) {
    const name = string(), shape = Array.from({ length: u32() }, u64).reverse();
    list.push({ name, shape, type: u32(), offset: u64() });
  }
  const align = meta["general.alignment"] || 32, start = Math.ceil(at / align) * align, tensors = {};
  for (const { name, shape, type, offset } of list) {
    tensors[name] = { shape, data: unpack(buffer, start + offset, type, shape.reduce((a, b) => a * b, 1)) };
  }
  return { meta, tensors };
}

// f32, f16, q8_0 and q4_0 tensors -> Float32Array
function unpack(buffer, start, type, count) {
  if (type === 0) return new Float32Array(buffer.slice(start, start + 4 * count));
  const view = new DataView(buffer, start), out = new Float32Array(count);
  if (type === 1) {
    for (let i = 0; i < count; i++) out[i] = half(view.getUint16(2 * i, true));
  } else if (type === 8) {
    for (let i = 0; i < count; i++) {
      const block = (i >> 5) * 34;
      out[i] = half(view.getUint16(block, true)) * view.getInt8(block + 2 + (i & 31));
    }
  } else if (type === 2) {
    for (let i = 0; i < count; i++) {
      const block = (i >> 5) * 18, byte = view.getUint8(block + 2 + (i & 15));
      out[i] = half(view.getUint16(block, true)) * (((i & 16) ? byte >> 4 : byte & 15) - 8);
    }
  } else {
    throw new Error(`gguf tensor type ${type} is not supported`);
  }
  return out;
}

function half(bits) {
  const exponent = (bits >> 10) & 31, fraction = bits & 1023, sign = bits >> 15 ? -1 : 1;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

// the model

// y (rows, outs) = x (rows, ins) @ w (outs, ins)^T + bias, in 4x4 tiles (edge tiles repeat the last row or output)
function matmul(x, rows, w, outs, ins, bias) {
  const y = new Float32Array(rows * outs);
  for (let r = 0; r < rows; r += 4) {
    const r1 = Math.min(r + 1, rows - 1), r2 = Math.min(r + 2, rows - 1), r3 = Math.min(r + 3, rows - 1);
    const x0 = r * ins, x1 = r1 * ins, x2 = r2 * ins, x3 = r3 * ins;
    for (let o = 0; o < outs; o += 4) {
      const o1 = Math.min(o + 1, outs - 1), o2 = Math.min(o + 2, outs - 1), o3 = Math.min(o + 3, outs - 1);
      const w0 = o * ins, w1 = o1 * ins, w2 = o2 * ins, w3 = o3 * ins;
      let a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
      let a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
      for (let i = 0; i < ins; i++) {
        const p0 = x[x0 + i], p1 = x[x1 + i], p2 = x[x2 + i], p3 = x[x3 + i];
        const q0 = w[w0 + i], q1 = w[w1 + i], q2 = w[w2 + i], q3 = w[w3 + i];
        a00 += p0 * q0; a01 += p0 * q1; a02 += p0 * q2; a03 += p0 * q3;
        a10 += p1 * q0; a11 += p1 * q1; a12 += p1 * q2; a13 += p1 * q3;
        a20 += p2 * q0; a21 += p2 * q1; a22 += p2 * q2; a23 += p2 * q3;
        a30 += p3 * q0; a31 += p3 * q1; a32 += p3 * q2; a33 += p3 * q3;
      }
      const b0 = bias ? bias[o] : 0, b1 = bias ? bias[o1] : 0, b2 = bias ? bias[o2] : 0, b3 = bias ? bias[o3] : 0;
      let at = r * outs;
      y[at + o] = a00 + b0; y[at + o1] = a01 + b1; y[at + o2] = a02 + b2; y[at + o3] = a03 + b3;
      at = r1 * outs;
      y[at + o] = a10 + b0; y[at + o1] = a11 + b1; y[at + o2] = a12 + b2; y[at + o3] = a13 + b3;
      at = r2 * outs;
      y[at + o] = a20 + b0; y[at + o1] = a21 + b1; y[at + o2] = a22 + b2; y[at + o3] = a23 + b3;
      at = r3 * outs;
      y[at + o] = a30 + b0; y[at + o1] = a31 + b1; y[at + o2] = a32 + b2; y[at + o3] = a33 + b3;
    }
  }
  return y;
}

function layerNorm(x, rows, { weight, bias }) {
  const width = weight.length, y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    const row = r * width;
    let mean = 0, spread = 0;
    for (let i = 0; i < width; i++) mean += x[row + i];
    mean /= width;
    for (let i = 0; i < width; i++) spread += (x[row + i] - mean) ** 2;
    const scale = 1 / Math.sqrt(spread / width + 1e-5);
    for (let i = 0; i < width; i++) y[row + i] = (x[row + i] - mean) * scale * weight[i] + bias[i];
  }
  return y;
}

// exact gelu, with erf from abramowitz & stegun 7.1.26 (error below 1.5e-7)
function gelu(x) {
  for (let i = 0; i < x.length; i++) {
    const z = Math.abs(x[i]) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
    const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
    x[i] = 0.5 * x[i] * (1 + (x[i] < 0 ? -erf : erf));
  }
  return x;
}

function add(x, y) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}

export class KintuGGUF {
  constructor(file) {
    const tensor = (name) => {
      if (!file.tensors[name]) throw new Error(`the GGUF file has no tensor ${name}`);
      return file.tensors[name];
    };
    const layer = (name, withBias = true) => ({
      weight: tensor(name + ".weight").data, shape: tensor(name + ".weight").shape,
      bias: withBias ? tensor(name + ".bias").data : null,
    });
    const meta = file.meta;
    this.vocab = meta["tokenizer.ggml.tokens"];
    this.heads = meta["whisper-ctc.attention.head_count"];
    this.width = meta["whisper-ctc.embedding_length"];
    this.conv1 = layer("encoder.conv1");
    this.conv2 = layer("encoder.conv2");
    this.positions = tensor("encoder.embed_positions.weight").data;
    this.layers = Array.from({ length: meta["whisper-ctc.block_count"] }, (_, i) => {
      const at = `encoder.layers.${i}.`;
      return {
        norm1: layer(at + "self_attn_layer_norm"), q: layer(at + "self_attn.q_proj"), k: layer(at + "self_attn.k_proj", false),
        v: layer(at + "self_attn.v_proj"), out: layer(at + "self_attn.out_proj"), norm2: layer(at + "final_layer_norm"),
        fc1: layer(at + "fc1"), fc2: layer(at + "fc2"),
      };
    });
    this.norm = layer("encoder.layer_norm");
    this.head = layer("head");
  }

  // (80, 3000) log-mels -> (1500, vocab) logits
  logits(features) {
    const d = this.width, t2 = OUTPUT_FRAMES;
    // conv1 (80 -> d, kernel 3, padding 1) as a matmul over 3-frame windows
    let cols = new Float32Array(INPUT_FRAMES * N_MELS * 3);
    for (let t = 0; t < INPUT_FRAMES; t++) {
      for (let i = 0; i < N_MELS; i++) {
        for (let k = 0; k < 3; k++) {
          const from = t + k - 1;
          if (from >= 0 && from < INPUT_FRAMES) cols[(t * N_MELS + i) * 3 + k] = features[i * INPUT_FRAMES + from];
        }
      }
    }
    let h = gelu(matmul(cols, INPUT_FRAMES, this.conv1.weight, d, N_MELS * 3, this.conv1.bias));
    // conv2 (d -> d, kernel 3, stride 2, padding 1)
    cols = new Float32Array(t2 * d * 3);
    for (let t = 0; t < t2; t++) {
      for (let k = 0; k < 3; k++) {
        const from = 2 * t + k - 1;
        if (from < 0 || from >= INPUT_FRAMES) continue;
        for (let i = 0; i < d; i++) cols[(t * d + i) * 3 + k] = h[from * d + i];
      }
    }
    h = gelu(matmul(cols, t2, this.conv2.weight, d, d * 3, this.conv2.bias));
    add(h, this.positions);
    for (const layer of this.layers) {
      add(h, this.attention(layerNorm(h, t2, layer.norm1), layer));
      const hidden = gelu(matmul(layerNorm(h, t2, layer.norm2), t2, layer.fc1.weight, layer.fc1.shape[0], d, layer.fc1.bias));
      add(h, matmul(hidden, t2, layer.fc2.weight, d, layer.fc1.shape[0], layer.fc2.bias));
    }
    h = layerNorm(h, t2, this.norm);
    return matmul(h, t2, this.head.weight, this.vocab.length, d, this.head.bias);
  }

  attention(x, layer) {
    const t2 = OUTPUT_FRAMES, d = this.width, heads = this.heads, w = d / heads, scale = 1 / Math.sqrt(w);
    const q = matmul(x, t2, layer.q.weight, d, d, layer.q.bias);
    const k = matmul(x, t2, layer.k.weight, d, d, null);
    const v = matmul(x, t2, layer.v.weight, d, d, layer.v.bias);
    const mixed = new Float32Array(t2 * d);
    const qh = new Float32Array(t2 * w), kh = new Float32Array(t2 * w), vt = new Float32Array(w * t2);
    for (let h = 0; h < heads; h++) {
      for (let t = 0; t < t2; t++) {
        for (let i = 0; i < w; i++) {
          const from = t * d + h * w + i;
          qh[t * w + i] = q[from] * scale;
          kh[t * w + i] = k[from];
          vt[i * t2 + t] = v[from];
        }
      }
      const scores = matmul(qh, t2, kh, t2, w, null);
      for (let t = 0; t < t2; t++) {
        const row = t * t2;
        let top = -Infinity, total = 0;
        for (let j = 0; j < t2; j++) if (scores[row + j] > top) top = scores[row + j];
        for (let j = 0; j < t2; j++) total += scores[row + j] = Math.exp(scores[row + j] - top);
        for (let j = 0; j < t2; j++) scores[row + j] /= total;
      }
      const heard = matmul(scores, t2, vt, w, t2, null);
      for (let t = 0; t < t2; t++) mixed.set(heard.subarray(t * w, (t + 1) * w), t * d + h * w);
    }
    return matmul(mixed, t2, layer.out.weight, d, d, layer.out.bias);
  }
}

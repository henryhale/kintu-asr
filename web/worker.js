// Runs Kintu ASR off the main thread, either as ONNX (ONNX Runtime Web) or as GGUF in plain
// JavaScript (kintu.js). Messages in: {type: "load", model} and {type: "transcribe", id, audio}
// with 16 kHz mono samples. Messages out: status, ready, partial (the text so far, after each
// 30 s window), done, error. Nothing is downloaded before "load".

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
// the model files, straight from the hugging face repository
const BASE = "https://huggingface.co/henryhale/Kintu-ASR-1.0/resolve/main/";
const FILES = {
  int8: "onnx/model_int8.onnx", q4: "onnx/model_q4.onnx", fp32: "onnx/model_fp32.onnx",
  q8_0: "gguf/model-q8_0.gguf", q4_0: "gguf/model-q4_0.gguf", f16: "gguf/model-f16.gguf",
};

// bump when the model files change, so browsers fetch them again
const VERSION = "1.0";

let kintu = null, predict = null, vocab = null;

const status = (text, progress) => postMessage({ type: "status", text, progress });

// downloaded files are kept in the browser's cache storage: a second visit starts without the network
async function download(url, label) {
  const key = `${url}?v=${VERSION}`;
  let store = null;
  try {
    store = await caches.open("kintu-asr-" + VERSION);
    const hit = await store.match(key);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (error) { store = null; }
  const bytes = await fetchBytes(key, label);
  if (store) store.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

async function fetchBytes(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    status(label, received / total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function loadModel(model) {
  if (!FILES[model]) throw new Error(`unknown model ${model}`);
  predict = vocab = null;
  kintu ||= await import("./kintu.js");
  if (FILES[model].endsWith(".gguf")) await loadGGUF(FILES[model]);
  else await loadONNX(FILES[model]);
}

// gguf: one file holds the weights and the alphabet; kintu.js runs it with no runtime
async function loadGGUF(file) {
  const bytes = await download(BASE + file, "Downloading the model");
  status("Starting the model");
  const model = new kintu.KintuGGUF(kintu.readGGUF(bytes.buffer));
  vocab = model.vocab;
  predict = (features) => model.logits(features);
}

async function loadONNX(file) {
  if (typeof ort === "undefined") importScripts(ORT + "ort.wasm.min.js");
  vocab = (await (await fetch(BASE + "config.json")).json()).vocab;
  const bytes = await download(BASE + file, "Downloading the model");
  status("Starting the model");
  ort.env.wasm.wasmPaths = ORT;
  // threads need a cross-origin isolated page, which github pages is not
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  predict = async (features) => {
    const output = await session.run({ input_features: new ort.Tensor("float32", features, [1, 80, 3000]) });
    return output.logits.data;
  };
}

async function transcribe({ id, audio }) {
  const started = performance.now();
  const text = await kintu.transcribe(audio, predict, vocab, {
    onWindow: (index, total, soFar) => postMessage({ type: "partial", id, index, total, text: soFar }),
  });
  postMessage({ type: "done", id, text, seconds: audio.length / kintu.SAMPLING_RATE,
                windows: kintu.windows(audio.length, kintu.MAX_SAMPLES, 4 * kintu.SAMPLING_RATE).length,
                totalTime: performance.now() - started });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await loadModel(data.model);
      postMessage({ type: "ready" });
    } else if (data.type === "transcribe") {
      await transcribe(data);
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: String((error && error.message) || error) });
  }
};

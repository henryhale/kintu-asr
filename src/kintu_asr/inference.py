"""Transcribe audio of any length with PyTorch, ONNX Runtime or GGUF weights.

The model code comes from this package; only weights and config.json are read from the
model source (a Hub repo id or a local folder).

    from kintu_asr.inference import Transcriber
    asr = Transcriber()                                       # PyTorch, henryhale/Kintu-ASR-1.0
    asr = Transcriber(backend='onnx')                         # ONNX Runtime, int8 weights
    asr = Transcriber(backend='gguf')                         # GGUF q8_0, dequantized into PyTorch
    print(asr.transcribe('clip.wav'))

Long audio: the model reads at most 30 s at a time, so longer audio is cut into overlapping
windows. Each window gives every encoder frame (20 ms) a best symbol; from each window only
the frames away from its edges are kept (the first and last windows keep their outer edge),
so every moment of the audio is read from exactly one window with context on both sides. The
kept frames are joined in time order and CTC-decoded once, so a word split across two windows
is not duplicated or dropped.
"""

import json
import os
from collections.abc import Callable

import numpy as np

from .audio import BASE_MODEL, MAX_AUDIO_SEC, SAMPLES_PER_OUTPUT_FRAME, SAMPLING_RATE, features, load_audio, valid_frames
from .decoding import ctc_collapse
from .model import CONFIG_FILE
from .text import BLANK_ID

DEFAULT_MODEL = 'henryhale/Kintu-ASR-1.0'
DEFAULT_ONNX_FILE = 'onnx/model_int8.onnx'
DEFAULT_GGUF_FILE = 'gguf/model-q8_0.gguf'


def torch_predict(model, device: str = 'cpu') -> Callable[[np.ndarray], np.ndarray]:
    """(batch, 80, 3000) features -> (batch, 1500, vocab) logits, both NumPy, through a torch model."""
    import torch

    model = model.to(device).eval()

    def predict(feats):
        with torch.no_grad():
            return model(torch.from_numpy(feats).to(device)).float().cpu().numpy()
    return predict


def onnx_predict(path: str, providers=('CPUExecutionProvider',)) -> Callable[[np.ndarray], np.ndarray]:
    """The same as torch_predict, through an ONNX file (input 'input_features', output 'logits')."""
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=list(providers))
    return lambda feats: session.run(['logits'], {'input_features': feats})[0]


def _local_folder(source: str, files: list[str], revision: str | None) -> str:
    if os.path.isdir(source):
        return source
    from huggingface_hub import snapshot_download

    return snapshot_download(source, revision=revision, allow_patterns=files)


class Transcriber:
    """model: a Hub repo id, a local folder (save_pretrained/exports) or, for backend='torch', a .pt checkpoint.

    backend='torch' reads model.safetensors (needs nothing beyond the core install);
    backend='onnx' reads onnx_file (onnx/model_fp32.onnx, onnx/model_int8.onnx or onnx/model_q4.onnx)
    and needs the [onnx] extra.
    backend='gguf' reads gguf_file (gguf/model-f16.gguf, gguf/model-q8_0.gguf or gguf/model-q4_0.gguf),
    dequantized to fp32 and run with PyTorch, and needs the [gguf] extra.
    chunk_sec: window length for long audio (at most 30 s); audio up to this long is read in one pass.
    stride_sec: context on each side of a window that is read but not kept (2 * stride_sec < chunk_sec).
    """

    def __init__(self, model: str = DEFAULT_MODEL, backend: str = 'torch', onnx_file: str = DEFAULT_ONNX_FILE,
                 device: str = 'cpu', revision: str | None = None, chunk_sec: float = MAX_AUDIO_SEC,
                 stride_sec: float = 4.0, gguf_file: str = DEFAULT_GGUF_FILE):
        if not 0 < chunk_sec <= MAX_AUDIO_SEC:
            raise ValueError(f'chunk_sec must be in (0, {MAX_AUDIO_SEC:g}]')
        if not 0 <= 2 * stride_sec < chunk_sec:
            raise ValueError('stride_sec must be >= 0 and 2 * stride_sec < chunk_sec')
        f = SAMPLES_PER_OUTPUT_FRAME  # windows start and end on encoder frame boundaries
        self.chunk = int(chunk_sec * SAMPLING_RATE) // f * f
        self.stride = int(stride_sec * SAMPLING_RATE) // f * f
        self.step = self.chunk - 2 * self.stride

        self.backend = backend
        if backend == 'torch':
            from .model import KintuCTC

            net = KintuCTC.from_pretrained(model, revision=revision, device=device)
            self.vocab, self.base_model = net.vocab, net.base_model
            self.blank = BLANK_ID
            self._predict = torch_predict(net, device)
        elif backend in ('onnx', 'gguf'):
            weights = onnx_file if backend == 'onnx' else gguf_file
            folder = _local_folder(model, [CONFIG_FILE, weights], revision)
            with open(os.path.join(folder, CONFIG_FILE), encoding='utf-8') as f:
                config = json.load(f)
            self.vocab = config['vocab']
            self.base_model = config.get('base_model', BASE_MODEL)
            self.blank = config.get('blank_id', BLANK_ID)
            if backend == 'onnx':
                self._predict = onnx_predict(os.path.join(folder, weights))
            else:
                from .export.gguf import load_gguf_model

                net = load_gguf_model(os.path.join(folder, weights), self.vocab, self.base_model)
                self._predict = torch_predict(net, device)
        else:
            raise ValueError("backend must be 'torch', 'onnx' or 'gguf'")

    def logits(self, feats: np.ndarray) -> np.ndarray:
        """(batch, 80, 3000) float32 features -> (batch, 1500, vocab) logits."""
        return self._predict(feats)

    def windows(self, n_samples: int) -> list[tuple[int, int, int]]:
        """(start sample, first kept frame, end kept frame) of each window, frames relative to the window."""
        f = SAMPLES_PER_OUTPUT_FRAME
        out, start = [], 0
        while True:
            first = start == 0
            last = start + self.chunk >= n_samples
            lo = 0 if first else self.stride // f
            hi = valid_frames(min(self.chunk, n_samples - start)) if last else (self.chunk - self.stride) // f
            out.append((start, lo, hi))
            if last:
                return out
            start += self.step

    def transcribe_arrays(self, audios, batch_size: int = 16) -> list[str]:
        """audios: 16 kHz mono float arrays of any length. batch_size: windows per forward pass."""
        jobs = []  # (audio index, window audio, first kept frame, end kept frame), in time order
        for k, audio in enumerate(audios):
            audio = np.asarray(audio, dtype=np.float32)
            if len(audio):
                jobs += [(k, audio[s:s + self.chunk], lo, hi) for s, lo, hi in self.windows(len(audio))]

        kept = [[] for _ in audios]
        for i in range(0, len(jobs), batch_size):
            batch = jobs[i:i + batch_size]
            ids = self.logits(features([w for _, w, _, _ in batch], base_model=self.base_model)).argmax(-1)
            for (k, _, lo, hi), row in zip(batch, ids):
                kept[k].append(row[lo:hi])
        return [ctc_collapse(np.concatenate(rows) if rows else [], self.vocab, self.blank) for rows in kept]

    def transcribe(self, path: str) -> str:
        """Transcribe an audio file of any length (any format librosa reads)."""
        return self.transcribe_arrays([load_audio(path, max_samples=None)])[0]

    def transcribe_files(self, paths: list[str], batch_size: int = 16) -> list[str]:
        out = []
        for i in range(0, len(paths), batch_size):
            audios = [load_audio(p, max_samples=None) for p in paths[i:i + batch_size]]
            out += self.transcribe_arrays(audios, batch_size)
        return out

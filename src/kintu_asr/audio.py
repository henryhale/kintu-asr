"""Audio loading, Whisper log-mel features, frame lengths and SpecAugment.

Whisper always reads one 30 s window: 3000 mel frames of 10 ms, halved by the encoder's
second convolution to 1500 output frames of 20 ms. Shorter clips are padded, so only the
first valid_frames(n_samples) output frames hold real audio.
"""

import random

import numpy as np

BASE_MODEL = 'openai/whisper-tiny'
SAMPLING_RATE = 16000
MAX_AUDIO_SEC = 30.0
MAX_SAMPLES = int(MAX_AUDIO_SEC * SAMPLING_RATE)
HOP_LENGTH = 160
N_MELS = 80
INPUT_FRAMES = 3000
OUTPUT_FRAMES = 1500
SAMPLES_PER_OUTPUT_FRAME = 2 * HOP_LENGTH  # one encoder frame = 20 ms = 320 samples


def mel_frames(n_samples: int) -> int:
    """Mel frames that hold real audio (the rest of the 3000 is padding)."""
    return min(INPUT_FRAMES, n_samples // HOP_LENGTH + 1)


def valid_frames(n_samples: int) -> int:
    """Encoder output frames that hold real audio (the rest of the 1500 is padding)."""
    return min(OUTPUT_FRAMES, (mel_frames(n_samples) + 1) // 2)


def load_audio(path: str, max_samples: int | None = MAX_SAMPLES) -> np.ndarray:
    """16 kHz mono float32, cut to max_samples (None keeps the whole file)."""
    import librosa

    audio, _ = librosa.load(path, sr=SAMPLING_RATE, mono=True)
    audio = audio.astype(np.float32)
    return audio if max_samples is None else audio[:max_samples]


_FEATURE_EXTRACTORS = {}


def feature_extractor(base_model: str = BASE_MODEL):
    """The Whisper feature extractor, loaded once per process."""
    if base_model not in _FEATURE_EXTRACTORS:
        from transformers import WhisperFeatureExtractor

        _FEATURE_EXTRACTORS[base_model] = WhisperFeatureExtractor.from_pretrained(base_model)
    return _FEATURE_EXTRACTORS[base_model]


def features(audios, return_tensors: str = 'np', base_model: str = BASE_MODEL):
    """Whisper log-mel features padded to 30 s: (batch, 80, 3000) float32.

    audios: 16 kHz mono arrays; only the first 30 s of each is used.
    return_tensors: 'np' or 'pt'.
    """
    audios = [np.asarray(a, dtype=np.float32)[:MAX_SAMPLES] for a in audios]
    feats = feature_extractor(base_model)(
        audios, sampling_rate=SAMPLING_RATE, return_tensors=return_tensors
    ).input_features
    return feats.astype(np.float32) if return_tensors == 'np' else feats.float()


def spec_augment(feats, frames, n_freq=2, max_f=10, n_time=2, max_t=40, rng=random):
    """Mask random mel bands and time spans in place with the batch mean.

    feats: (batch, 80, 3000) tensor or array; frames: real (unpadded) mel frames per clip,
    so time masks fall on audio rather than padding.
    """
    batch, n_mels, _ = feats.shape
    fill = feats.mean()
    for b in range(batch):
        for _ in range(n_freq):
            w = rng.randint(0, max_f)
            f0 = rng.randint(0, n_mels - w)
            feats[b, f0:f0 + w, :] = fill
        length = frames[b]
        for _ in range(n_time):
            w = rng.randint(0, min(max_t, max(1, length // 10)))
            t0 = rng.randint(0, max(0, length - w))
            feats[b, :, t0:t0 + w] = fill
    return feats

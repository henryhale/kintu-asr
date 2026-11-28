"""WER/CER evaluation. Error rates are fractions (0.383 = 38.3%). Needs the [train] extra.

Two inputs are supported:
- evaluate_dataset: a decoded datasets.Dataset (the held-out splits from data.make_splits),
  run through a torch model.
- load_eval_clips + score_clips: clips streamed from an official split, run through any
  predict function (PyTorch, ONNX, GGUF weights), so every export is scored the same way.
"""

import io
from collections.abc import Callable

import numpy as np
import torch

from .audio import MAX_SAMPLES, SAMPLING_RATE, features, valid_frames
from .data import AUDIO_COL, DATASET_CONFIG, DATASET_ID, TEXT_COL, Collator
from .decoding import ctc_greedy
from .text import normalize


def score(refs: list[str], hyps: list[str]):
    """WER, CER and the (reference, hypothesis) pairs scored; empty references are left out."""
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps), pairs


@torch.no_grad()
def evaluate_dataset(model, ds, device: str = 'cpu', max_clips: int | None = None, batch_size: int = 32,
                     num_workers: int = 0, seed: int = 42, audio_col: str = AUDIO_COL, text_col: str = TEXT_COL):
    """Greedy-decode ds with model (a KintuCTC, not a DataParallel wrapper) and score it.

    max_clips: score a fixed random subset (same seed, same clips) to keep evaluation fast.
    Leaves the model in eval mode.
    """
    from torch.utils.data import DataLoader

    model.eval()
    if max_clips and len(ds) > max_clips:
        ds = ds.shuffle(seed=seed).select(range(max_clips))
    collate = Collator(model.vocab, train=False, audio_col=audio_col, text_col=text_col, base_model=model.base_model)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)
    refs, hyps = [], []
    for feats, out_lens, _, _, texts in loader:
        hyps += ctc_greedy(model(feats.to(device)), out_lens, model.vocab)
        refs += texts
    return score(refs, hyps)


def load_eval_clips(split: str | None = 'test', max_clips: int = 20, dataset_id: str = DATASET_ID,
                    config: str = DATASET_CONFIG, audio_col: str = AUDIO_COL, text_col: str = TEXT_COL):
    """The first max_clips labeled clips (30 s or shorter) of an official split, never the train split.

    split=None tries 'test', then 'validation', then 'dev'. Returns (split, [(audio, normalized text)]);
    the clip list is empty when no labeled split is found.
    """
    import librosa
    import soundfile as sf
    from datasets import Audio, get_dataset_split_names, load_dataset

    config = config or None
    splits = get_dataset_split_names(dataset_id, config)
    for name in [split] if split else ['test', 'validation', 'dev']:
        if name not in splits or name == 'train':
            continue
        stream = load_dataset(dataset_id, config, split=name, streaming=True)
        stream = stream.cast_column(audio_col, Audio(decode=False))
        clips, seen = [], 0
        for ex in stream:
            seen += 1
            if seen >= 200 and not clips:
                break  # an unlabeled split: give up early
            text = normalize(ex.get(text_col) or '')
            raw = ex[audio_col].get('bytes') if ex.get(audio_col) else None
            if not text or not raw:
                continue
            try:
                audio, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
            except Exception:
                continue
            audio = audio.mean(axis=1)
            if sr != SAMPLING_RATE:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLING_RATE)
            if not 0 < len(audio) <= MAX_SAMPLES:
                continue
            clips.append((audio.astype(np.float32), text))
            if len(clips) >= max_clips:
                break
        if clips:
            return name, clips
        print(f'split {name!r} has no labeled clips')
    print(f'no labeled non-train split found in {splits}')
    return None, []


def score_clips(predict: Callable[[np.ndarray], np.ndarray], clips, vocab, batch_size: int = 16,
                base_model: str | None = None):
    """Score clips from load_eval_clips.

    predict: (batch, 80, 3000) float32 features -> (batch, 1500, vocab) logits, as NumPy.
    """
    kwargs = {'base_model': base_model} if base_model else {}
    refs, hyps = [], []
    for i in range(0, len(clips), batch_size):
        chunk = clips[i:i + batch_size]
        audios = [a for a, _ in chunk]
        logits = predict(features(audios, **kwargs))
        hyps += ctc_greedy(logits, [valid_frames(len(a)) for a in audios], vocab)
        refs += [t for _, t in chunk]
    return score(refs, hyps)

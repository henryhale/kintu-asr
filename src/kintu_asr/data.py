"""Training data: sample hours of a dataset split, carve splits, and collate batches.

Needs the [train] extra (datasets). The defaults are the Luganda ASR part of google/WaxalNLP.
"""

import io

import numpy as np
import torch

from .audio import BASE_MODEL, MAX_AUDIO_SEC, MAX_SAMPLES, SAMPLING_RATE, features, mel_frames, spec_augment, valid_frames
from .text import encode, normalize

DATASET_ID = 'google/WaxalNLP'
DATASET_CONFIG = 'lug_asr'
AUDIO_COL = 'audio'
TEXT_COL = 'transcription'


def sample_hours(hours: float, dataset_id: str = DATASET_ID, config: str = DATASET_CONFIG,
                 split: str = 'train', max_sec: float = MAX_AUDIO_SEC, seed: int = 42,
                 buffer_size: int = 2000, audio_col: str = AUDIO_COL, text_col: str = TEXT_COL,
                 log_every: int = 500):
    """Stream the split in shuffled order and keep clips until `hours` of audio is collected.

    Only the kept clips are downloaded. Clips without a transcript, unreadable, or longer
    than max_sec are skipped. config: '' or None for datasets without configs.
    Returns a datasets.Dataset with undecoded audio bytes.
    """
    import soundfile as sf
    from datasets import Audio, Dataset, Features, Value, load_dataset

    stream = load_dataset(dataset_id, config or None, split=split, streaming=True)
    stream = stream.cast_column(audio_col, Audio(decode=False)).shuffle(seed=seed, buffer_size=buffer_size)

    rows, seconds, seen = [], 0.0, 0
    for ex in stream:
        seen += 1
        text, audio = (ex[text_col] or '').strip(), ex[audio_col]
        if not text or not audio.get('bytes'):
            continue
        try:
            info = sf.info(io.BytesIO(audio['bytes']))
        except Exception:
            continue
        duration = info.frames / info.samplerate
        if not 0 < duration <= max_sec:
            continue
        rows.append({audio_col: {'bytes': audio['bytes'], 'path': audio.get('path')}, text_col: text})
        seconds += duration
        if log_every and len(rows) % log_every == 0:
            print(f'  {len(rows)} clips, {seconds / 3600:.1f} h')
        if seconds >= hours * 3600:
            break

    feats = Features({audio_col: Audio(), text_col: Value('string')})
    sampled = Dataset.from_list(rows, features=feats)
    print(f'kept {len(sampled)} of {seen} clips streamed: {seconds / 3600:.1f} h')
    return sampled


def make_splits(ds, val_fraction: float = 0.05, test_fraction: float = 0.05, seed: int = 42,
                audio_col: str = AUDIO_COL):
    """Carve validation and test out of ds; audio is decoded at 16 kHz from here on."""
    from datasets import Audio

    s = ds.train_test_split(test_size=test_fraction, seed=seed)
    train, test = s['train'], s['test']
    s = train.train_test_split(test_size=val_fraction / (1 - test_fraction), seed=seed)
    train, val = s['train'], s['test']
    audio = Audio(sampling_rate=SAMPLING_RATE)
    return tuple(d.cast_column(audio_col, audio) for d in (train, val, test))


class Collator:
    """Turns dataset rows into (feats, out_lens, targets, target_lens, texts).

    feats: (B, 80, 3000) log-mels; out_lens: valid encoder frames per clip, so CTC only reads
    each clip's own frames; targets: concatenated character ids; texts: normalized references.
    A class rather than a closure so DataLoader workers can pickle it.
    """

    def __init__(self, vocab, train: bool, augment: bool = True, audio_col: str = AUDIO_COL,
                 text_col: str = TEXT_COL, base_model: str = BASE_MODEL):
        self.char_ids = {c: i for i, c in enumerate(vocab)}
        self.augment = train and augment
        self.audio_col, self.text_col, self.base_model = audio_col, text_col, base_model

    def __call__(self, batch):
        audios = [np.asarray(ex[self.audio_col]['array'], dtype=np.float32)[:MAX_SAMPLES] for ex in batch]
        feats = features(audios, return_tensors='pt', base_model=self.base_model)
        if self.augment:
            feats = spec_augment(feats, [mel_frames(len(a)) for a in audios])
        out_lens = torch.tensor([valid_frames(len(a)) for a in audios])

        texts = [normalize(ex[self.text_col]) for ex in batch]
        ids = [encode(t, self.char_ids) for t in texts]
        targets = torch.tensor([i for s in ids for i in s], dtype=torch.long)
        target_lens = torch.tensor([len(s) for s in ids])
        return feats, out_lens, targets, target_lens, texts

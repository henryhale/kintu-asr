"""The model: the Whisper-tiny encoder plus one linear CTC layer over the alphabet.

State-dict keys are `encoder.*` and `head.*` (Dropout has no weights), the same as the
published henryhale/Kintu-ASR-1.0 weights and the training notebook's best.pt files.
"""

import json
import os

import torch
import torch.nn as nn

from .audio import (
    BASE_MODEL, HOP_LENGTH, INPUT_FRAMES, MAX_AUDIO_SEC, N_MELS, OUTPUT_FRAMES, SAMPLING_RATE,
)
from .text import BLANK_ID, TEXT_NORMALIZATION

CONFIG_FILE = 'config.json'
WEIGHTS_FILE = 'model.safetensors'
VOCAB_FILE = 'vocab.json'


class KintuCTC(nn.Module):
    def __init__(self, encoder, vocab, base_model: str = BASE_MODEL, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder  # Whisper-tiny: 4 layers, 384 dims, 1500 frames of 20 ms per 30 s
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.d_model, len(vocab))
        self.vocab = list(vocab)
        self.base_model = base_model
        self.freeze_conv = False
        self.amp = False  # fp16 autocast on CUDA; set by the trainer

    @classmethod
    def from_whisper(cls, vocab, base_model: str = BASE_MODEL, freeze_conv: bool = True,
                     dropout: float = 0.1) -> 'KintuCTC':
        """For training: pretrained Whisper encoder weights and a new, untrained head."""
        from transformers import WhisperModel

        encoder = WhisperModel.from_pretrained(base_model).encoder
        if freeze_conv:
            encoder.conv1.requires_grad_(False)
            encoder.conv2.requires_grad_(False)
        encoder.embed_positions.requires_grad_(False)
        model = cls(encoder, vocab, base_model, dropout)
        model.freeze_conv = freeze_conv
        return model

    @classmethod
    def from_config(cls, config: dict) -> 'KintuCTC':
        """An untrained model with the architecture in config (base_model and vocab)."""
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        base_model = config.get('base_model', BASE_MODEL)
        # eager attention traces cleanly for the ONNX export
        whisper_config = WhisperConfig.from_pretrained(base_model, attn_implementation='eager')
        return cls(WhisperEncoder(whisper_config), config['vocab'], base_model)

    @classmethod
    def from_pretrained(cls, source: str, revision: str | None = None, device: str = 'cpu') -> 'KintuCTC':
        """Load from a Hub repo id, a local folder (save_pretrained) or a training .pt checkpoint."""
        if os.path.isfile(source):
            return load_checkpoint(source, device)
        if os.path.isdir(source):
            folder = source
        else:
            from huggingface_hub import snapshot_download

            folder = snapshot_download(source, revision=revision, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE])
        from safetensors.torch import load_file

        with open(os.path.join(folder, CONFIG_FILE), encoding='utf-8') as f:
            model = cls.from_config(json.load(f))
        model.load_state_dict(load_file(os.path.join(folder, WEIGHTS_FILE)))
        return model.to(device).eval()

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """(batch, 80, 3000) log-mels -> (batch, 1500, vocab) logits."""
        # autocast inside forward so every DataParallel replica thread runs in fp16
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp and input_features.is_cuda):
            hidden = self.encoder(input_features).last_hidden_state
            return self.head(self.dropout(hidden))

    def config(self) -> dict:
        """Everything needed to rebuild the model and run it, written as config.json."""
        return {
            'architecture': 'Whisper-tiny encoder + linear CTC head',
            'base_model': self.base_model,
            'vocab': self.vocab,
            'blank_id': BLANK_ID,
            'sampling_rate': SAMPLING_RATE,
            'n_mels': N_MELS,
            'n_fft': 400,
            'hop_length': HOP_LENGTH,
            'input_frames': INPUT_FRAMES,
            'output_frames': OUTPUT_FRAMES,
            'max_audio_sec': MAX_AUDIO_SEC,
            'valid_output_frames': 'min(1500, (min(3000, n_samples // 160 + 1) + 1) // 2)',
            'feature_extractor': f'transformers.WhisperFeatureExtractor.from_pretrained("{self.base_model}")',
            'text_normalization': TEXT_NORMALIZATION,
            'decoding': 'greedy CTC',
        }

    def fp32_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().float().contiguous().cpu() for k, v in self.state_dict().items()}

    def save_pretrained(self, folder: str) -> None:
        """Write model.safetensors, config.json and vocab.json to folder."""
        from safetensors.torch import save_file

        os.makedirs(folder, exist_ok=True)
        save_file(self.fp32_state_dict(), os.path.join(folder, WEIGHTS_FILE), metadata={'format': 'pt'})
        with open(os.path.join(folder, CONFIG_FILE), 'w', encoding='utf-8') as f:
            json.dump(self.config(), f, ensure_ascii=False, indent=2)
        with open(os.path.join(folder, VOCAB_FILE), 'w', encoding='utf-8') as f:
            json.dump({c: i for i, c in enumerate(self.vocab)}, f, ensure_ascii=False, indent=2)


def save_checkpoint(model: KintuCTC, path: str) -> None:
    """A training checkpoint (model.pt), in the training notebook's best.pt format plus base_model."""
    torch.save({
        'model': model.state_dict(),  # plain keys: pass the unwrapped model, not DataParallel
        'vocab': model.vocab,
        'freeze_conv': model.freeze_conv,
        'max_audio_sec': MAX_AUDIO_SEC,
        'base_model': model.base_model,
    }, path)


def load_checkpoint(path: str, device: str = 'cpu') -> KintuCTC:
    """Load a model.pt from save_checkpoint, or a best.pt from the training notebook."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = KintuCTC.from_config({'vocab': ckpt['vocab'], 'base_model': ckpt.get('base_model', BASE_MODEL)})
    model.load_state_dict({k: v.float() for k, v in ckpt['model'].items()})
    model.freeze_conv = ckpt.get('freeze_conv', True)
    return model.to(device).eval()

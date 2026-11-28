"""GGUF exports. Needs the [gguf] extra.

Each file holds the weights, the alphabet (tokenizer.ggml.tokens), the model and audio settings
(`whisper-ctc.*` keys) and Whisper's mel filter bank (tensor `mel_filters`). Tensor names are
the state-dict keys of model.safetensors. llama.cpp and whisper.cpp cannot run these files: they
are for custom ggml code, or for loading back into PyTorch with read_gguf_state_dict.
"""

import os

import numpy as np
import torch

from ..audio import HOP_LENGTH, INPUT_FRAMES, SAMPLING_RATE, feature_extractor
from ..text import BLANK_ID, TEXT_NORMALIZATION

GGUF_ARCH = 'whisper-ctc'
GGUF_TYPES = ('f16', 'q8_0', 'q4_0')


def gguf_file(qtype: str) -> str:
    """Path inside an export folder, e.g. gguf/model-q8_0.gguf."""
    return f'gguf/model-{qtype}.gguf'


def write_gguf(model, path: str, qtype: str, name: str, license: str | None = None) -> str:
    """Write a KintuCTC to GGUF. name: the model name stored in the file's metadata (general.name).

    qtype: 'f16' (matrices f16), 'q8_0' or 'q4_0' (matrices whose rows are a multiple of 32 long
    in 32-value blocks, other matrices f16). Biases and norms (1-D tensors) stay fp32.
    """
    import gguf

    quant = {'q8_0': gguf.GGMLQuantizationType.Q8_0, 'q4_0': gguf.GGMLQuantizationType.Q4_0}
    if qtype not in GGUF_TYPES:
        raise ValueError(f'qtype must be one of {GGUF_TYPES}')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    cfg = model.encoder.config

    writer = gguf.GGUFWriter(path, arch=GGUF_ARCH)
    writer.add_name(name)
    writer.add_string('general.description', 'Luganda ASR: Whisper-tiny encoder + linear CTC head (greedy CTC decoding)')
    if license:
        writer.add_string('general.license', license)
    writer.add_string('general.base_model', model.base_model)
    writer.add_string(f'{GGUF_ARCH}.weights_type', qtype)
    for key, value in [
        ('context_length', cfg.max_source_positions),
        ('embedding_length', cfg.d_model),
        ('block_count', cfg.encoder_layers),
        ('attention.head_count', cfg.encoder_attention_heads),
        ('feed_forward_length', cfg.encoder_ffn_dim),
        ('audio.sampling_rate', SAMPLING_RATE),
        ('audio.n_mels', cfg.num_mel_bins),
        ('audio.n_fft', 400),
        ('audio.hop_length', HOP_LENGTH),
        ('audio.input_frames', INPUT_FRAMES),
        ('ctc.blank_id', BLANK_ID),
    ]:
        writer.add_uint32(f'{GGUF_ARCH}.{key}', int(value))
    writer.add_string(f'{GGUF_ARCH}.text_normalization', TEXT_NORMALIZATION)
    writer.add_token_list(model.vocab)

    for key, tensor in model.fp32_state_dict().items():
        arr = tensor.numpy()
        if arr.ndim < 2:
            writer.add_tensor(key, arr)
        elif qtype in quant and arr.shape[-1] % 32 == 0:
            writer.add_tensor(key, gguf.quants.quantize(arr, quant[qtype]), raw_dtype=quant[qtype])
        else:
            writer.add_tensor(key, arr.astype(np.float16))
    mel_filters = np.asarray(feature_extractor(model.base_model).mel_filters, dtype=np.float32)
    writer.add_tensor('mel_filters', mel_filters)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def read_gguf_state_dict(path: str) -> dict[str, torch.Tensor]:
    """The model weights of a GGUF file, dequantized to fp32 (mel_filters left out)."""
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        if t.name == 'mel_filters':
            continue
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))
        arr = gguf.quants.dequantize(t.data, t.tensor_type).reshape(shape)
        out[t.name] = torch.from_numpy(np.array(arr, dtype=np.float32))  # a writable copy
    return out


def load_gguf_model(path: str, vocab, base_model: str | None = None):
    """A KintuCTC with the (dequantized) weights of a GGUF file, e.g. to score it with torch_predict."""
    from ..model import KintuCTC

    config = {'vocab': list(vocab)}
    if base_model:
        config['base_model'] = base_model
    model = KintuCTC.from_config(config)
    model.load_state_dict(read_gguf_state_dict(path))
    return model.eval()

"""Exports of a trained model: ONNX (fp32, int8, q4) and GGUF (f16, q8_0, q4_0).

An export folder has the layout of the published model repo:
  model.safetensors, config.json, vocab.json   from KintuCTC.save_pretrained
  onnx/model_fp32.onnx, onnx/model_int8.onnx, onnx/model_q4.onnx
  gguf/model-f16.gguf, gguf/model-q8_0.gguf, gguf/model-q4_0.gguf
config.json's `files` map lists the files present, keyed onnx_fp32, onnx_int8, gguf_q8_0, ...
"""

import json
import os

from ..model import CONFIG_FILE, WEIGHTS_FILE


def ensure_pretrained(model, folder: str) -> None:
    """Write model.safetensors, config.json and vocab.json to folder unless config.json is already there."""
    if not os.path.exists(os.path.join(folder, CONFIG_FILE)):
        model.save_pretrained(folder)


def register_files(folder: str, files: dict[str, str]) -> None:
    """Merge files ({key: path relative to folder}) into config.json's `files` map."""
    path = os.path.join(folder, CONFIG_FILE)
    with open(path, encoding='utf-8') as f:
        config = json.load(f)
    config['files'] = {'safetensors': WEIGHTS_FILE, **config.get('files', {}), **files}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

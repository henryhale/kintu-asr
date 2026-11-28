<div align=center>

# Kintu ASR

[![Language: Luganda](https://img.shields.io/badge/language-Luganda-green)](#how-luganda-is-written)
[![Parameters: 8.2M](https://img.shields.io/badge/parameters-8.2M-lightgrey)](https://huggingface.co/henryhale/Kintu-ASR-1.0)
[![ONNX](https://img.shields.io/badge/ONNX-opset%2017-005CED?logo=onnx)](#onnx)
[![GGUF](https://img.shields.io/badge/GGUF-f16%20%7C%20q8__0%20%7C%20q4__0-8A2BE2)](#gguf)

[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/weights-CC%20BY--SA%204.0-blue)](#licences)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/henryhale/Kintu-ASR-1.0)
[![Base model](https://img.shields.io/badge/base%20model-openai%2Fwhisper--tiny-yellow?logo=huggingface)](https://huggingface.co/openai/whisper-tiny)
[![Dataset](https://img.shields.io/badge/dataset-WaxalNLP%20lug__asr-orange?logo=huggingface)](https://huggingface.co/datasets/google/WaxalNLP)

Code to train, run and export a small Luganda speech recognition model: the
encoder of [Whisper-tiny](https://huggingface.co/openai/whisper-tiny) with one
linear CTC layer on top that predicts a letter for every 20 ms of audio.

</div>

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/henryhale/kintu-asr.git
cd kintu-asr
pip install -e .
hf download henryhale/Kintu-ASR-1.0 --local-dir weights
```

The base install runs the model with PyTorch. Extras add the rest:

| Extra | For |
|---|---|
| `pip install -e ".[train]"` | training and evaluation (`datasets`, `jiwer`) |
| `pip install -e ".[onnx]"` | ONNX export and ONNX Runtime inference |
| `pip install -e ".[gguf]"` | GGUF export |
| `pip install -e ".[all]"` | everything |

## Quick start

```bash
python scripts/transcribe.py --model weights clip.wav
```

Without `--model`, the weights are fetched from [henryhale/Kintu-ASR-1.0](https://huggingface.co/henryhale/Kintu-ASR-1.0)
on first use. Audio of any length works: long files are read in overlapping
30 s windows.

Options: `--model` (Hub repo id, local folder or `.pt` checkpoint),
`--backend torch|onnx`, `--onnx-file`, `--device cuda`, `--chunk-sec`, `--stride-sec`.
Several files at once print one `path<TAB>text` line each.

From Python:

```python
from kintu_asr.inference import Transcriber

asr = Transcriber("weights")                 # PyTorch
# asr = Transcriber("weights", backend="onnx")  # ONNX Runtime, int8 weights (needs the onnx extra)
print(asr.transcribe("clip.wav"))
print(asr.transcribe_arrays([audio]))        # 16 kHz mono float arrays
```

## How Luganda is written

Transcripts are normalized the same way for training and scoring
([`text.py`](src/kintu_asr/text.py)), and the model writes in that form:

| Step | Example |
|---|---|
| Unicode NFC, lowercase | *Omukyala* → *omukyala* |
| All apostrophe variants (`‘ ’ ʼ ` ´`) → `'` | *n’omwana* → *n'omwana* |
| `ng'` → `ŋ`, so both spellings are one symbol | *ng'ombe* → *ŋombe* |
| Other punctuation → space | *kino, era.* → *kino era* |

The alphabet is the CTC blank plus every character of the normalized training
transcripts. It is part of the checkpoint, so changing the normalization means
retraining.

## ONNX

`onnx/model_fp32.onnx`, `onnx/model_int8.onnx` and `onnx/model_q4.onnx` are in the
[weights repository](https://huggingface.co/henryhale/Kintu-ASR-1.0).
To export your own: `python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir export`

Run it from Python without the `Transcriber`:

```python
import json
import onnxruntime as ort
from kintu_asr.audio import features, load_audio, valid_frames
from kintu_asr.decoding import ctc_greedy

vocab = json.load(open("weights/config.json"))["vocab"]
audio = load_audio("clip.wav")               # 16 kHz mono, first 30 s

session = ort.InferenceSession("weights/onnx/model_int8.onnx")
logits = session.run(["logits"], {"input_features": features([audio])})[0]
print(ctc_greedy(logits, [valid_frames(len(audio))], vocab)[0])
```

The graph takes `input_features` of shape `(batch, 80, 3000)` (Whisper log-mels
padded to 30 s) and returns `logits` of shape `(batch, 1500, vocab)`. Read only
the first `valid_frames(n_samples)` frames of each clip; the rest is padding.

## GGUF

`gguf/model-f16.gguf`, `gguf/model-q8_0.gguf` and `gguf/model-q4_0.gguf` hold the
weights, the alphabet (`tokenizer.ggml.tokens`), the model and audio settings
(`whisper-ctc.*` keys) and Whisper's mel filter bank. Tensor names are the same
as in `model.safetensors`. llama.cpp and whisper.cpp cannot run them: they are
for your own ggml code, or to load back into PyTorch with
`kintu_asr.export.gguf.load_gguf_model`.

To make them: `python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir export`

## Training

To train on Kaggle with two free T4 GPUs, see [notebooks/](notebooks/).

Command-line steps:

```bash
pip install -e ".[train]"

# 1. Sample 20 h of the train split, fine-tune, keep the best checkpoint by validation WER,
#    then score it on the held-out 5% test clips
python scripts/train.py --out-dir runs/kintu-asr \
  --train-hours 20 --max-steps 2500 --batch-size 64 \
  --encoder-lr 1e-4 --head-lr 1e-3 --warmup-steps 250 --eval-every 250

# 2. Score it on the official test split (never used for training)
python scripts/evaluate.py --model runs/kintu-asr/model.pt --split test --max-clips 100

# 3. Exports: model.safetensors, ONNX (fp32, int8, q4), GGUF (f16, q8_0, q4_0)
pip install -e ".[onnx,gguf]"
python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export
python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export

# 4. Compare every export with PyTorch fp32 and score each on the test split
python scripts/check_exports.py --dir runs/kintu-asr/export
```

Only the sampled clips are downloaded. Training uses every visible GPU (the
batch is split across them) and fp16 on CUDA. Early on the output is empty
(only blanks): that is normal for the first few hundred steps, but validation
CER should fall clearly below 75% by step 750.

`python scripts/train.py --help` lists every option. Out of GPU memory:
`--batch-size 32`. If WER is too high, try in order: more data
(`--train-hours 30` to `50`), more steps if validation WER is still falling,
`--encoder-lr 5e-5` if the loss jumps around, `--no-freeze-conv`.

## Licences

| What | Licence |
|---|---|
| Code in this repository | [Apache-2.0](LICENSE) |
| Released weights: `model.safetensors`, ONNX and GGUF files | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Training recordings (not distributed here) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

The model was trained on the Luganda ASR recordings of
[WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP) (`lug_asr`), which
lists them under CC BY-SA 4.0. The weights are therefore released under
CC BY-SA 4.0 too. They are fine-tuned from
[openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (Apache-2.0),
whose notice is kept.

To redistribute the weights, include the CC BY-SA 4.0 licence, keep any
changed weights under the same licence, and give this attribution:

> Kintu-ASR-1.0 by Henry Hale, fine-tuned from Whisper-tiny by OpenAI
> (Apache-2.0), on Luganda recordings from WaxalNLP (Makerere University;
> CC BY-SA 4.0).

## Credits

- [Whisper](https://huggingface.co/openai/whisper-tiny) by OpenAI: the pretrained encoder (Apache-2.0).
- [WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP): Luganda speech recordings by Makerere University, funded by Google and the Gates Foundation (CC BY-SA 4.0).

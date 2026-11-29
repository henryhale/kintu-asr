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

Train, run and export a small Luganda speech recognizer: the
[Whisper-tiny](https://huggingface.co/openai/whisper-tiny) encoder with a
linear CTC layer that predicts a letter every 20 ms.

![](./web/screenshot.png)

</div>

## Installation

Python 3.10+.

```bash
git clone https://github.com/henryhale/kintu-asr.git
cd kintu-asr
pip install -e .
hf download henryhale/Kintu-ASR-1.0 --local-dir weights
```

The base install runs PyTorch inference. Extras:

| Extra | For |
|---|---|
| `pip install -e ".[train]"` | training and evaluation |
| `pip install -e ".[onnx]"` | ONNX export and inference |
| `pip install -e ".[gguf]"` | GGUF export |
| `pip install -e ".[all]"` | everything |

## Quick start

```bash
python scripts/transcribe.py --model weights clip.wav
```

Without `--model`, weights are fetched from [henryhale/Kintu-ASR-1.0](https://huggingface.co/henryhale/Kintu-ASR-1.0).
Audio of any length works; long files are read in overlapping 30 s windows.

Options: `--model` (Hub repo, folder or `.pt`), `--backend torch|onnx|gguf`,
`--onnx-file`, `--gguf-file`, `--device cuda`, `--chunk-sec`, `--stride-sec`.
Multiple files print `path<TAB>text` per line.

From Python:

```python
from kintu_asr.inference import Transcriber

asr = Transcriber("weights")                    # PyTorch
# asr = Transcriber("weights", backend="onnx")  # ONNX Runtime, int8
# asr = Transcriber("weights", backend="gguf")  # GGUF q8_0
print(asr.transcribe("clip.wav"))
print(asr.transcribe_arrays([audio]))           # 16 kHz mono float arrays
```

## How Luganda is written

Transcripts are normalized for training and scoring
([`text.py`](src/kintu_asr/text.py)); the model outputs this form:

| Step | Example |
|---|---|
| NFC, lowercase | *Omukyala* → *omukyala* |
| Apostrophe variants (`‘ ’ ʼ ` ´`) → `'` | *n’omwana* → *n'omwana* |
| `ng'` → `ŋ` | *ng'ombe* → *ŋombe* |
| Other punctuation → space | *kino, era.* → *kino era* |

The alphabet (CTC blank + characters of the normalized training transcripts)
is stored in the checkpoint; changing the normalization means retraining.

## ONNX

`onnx/model_fp32.onnx`, `onnx/model_int8.onnx` and `onnx/model_q4.onnx` are in the
[weights repository](https://huggingface.co/henryhale/Kintu-ASR-1.0).
Export: `python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir export`

Without `Transcriber`:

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

Input `input_features`: `(batch, 80, 3000)` log-mels padded to 30 s. Output
`logits`: `(batch, 1500, vocab)`; only the first `valid_frames(n_samples)`
frames are audio.

## GGUF

`gguf/model-f16.gguf`, `gguf/model-q8_0.gguf` and `gguf/model-q4_0.gguf` hold the
weights, alphabet (`tokenizer.ggml.tokens`), settings (`whisper-ctc.*`) and mel
filters, with the same tensor names as `model.safetensors`. They are
dequantized into PyTorch on load (needs the `gguf` extra):

```bash
python scripts/transcribe.py --model weights --backend gguf clip.wav                 # q8_0
python scripts/transcribe.py --model weights --backend gguf --gguf-file gguf/model-q4_0.gguf clip.wav
```

Export: `python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir export`

## Web demo

[henryhale.github.io/kintu-asr](https://henryhale.github.io/kintu-asr/) runs the model in the browser:
record or upload audio, then transcribe with ONNX (ONNX Runtime Web, fast) or GGUF (plain
JavaScript in [`kintu.js`](web/kintu.js), slow). Audio never leaves the device.

```bash
cd web && python3 -m http.server 8000
```

## Training

On Kaggle (2× T4): see [notebooks/](notebooks/).

Command line:

```bash
pip install -e ".[train]"

# 0. Dataset (defaults shown); --dataset-config '' if it has no configs
DATA="--dataset-id google/WaxalNLP --dataset-config lug_asr --audio-col audio --text-col transcription"

# 1. Sample 20 h of train, fine-tune, keep the best checkpoint, score on held-out 5%
python scripts/train.py $DATA --out-dir runs/kintu-asr \
  --train-hours 20 --max-steps 2500 --batch-size 64 \
  --encoder-lr 1e-4 --head-lr 1e-3 --warmup-steps 250 --eval-every 250

# 2. Evaluate on an official split; --split auto tries test, validation, dev
python scripts/evaluate.py $DATA --model runs/kintu-asr/model.pt --split test --max-clips 100

# 3. Export safetensors, ONNX (fp32, int8, q4), GGUF (f16, q8_0, q4_0)
pip install -e ".[onnx,gguf]"
python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export
python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export

# 4. Compare exports with PyTorch fp32 and score each
python scripts/check_exports.py $DATA --dir runs/kintu-asr/export --split test
```

Only sampled clips are downloaded. Training uses all visible GPUs and fp16 on
CUDA. Blank output early on is normal; validation CER should drop well below
75% by step 750.

All options: `python scripts/train.py --help`. Out of memory: `--batch-size 32`.
High WER, try in order: `--train-hours 30`–`50`, more steps if validation WER
is still falling, `--encoder-lr 5e-5` if loss is unstable, `--no-freeze-conv`.

## Licences

| What | Licence |
|---|---|
| Code | [Apache-2.0](LICENSE) |
| Weights: `model.safetensors`, ONNX, GGUF | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Training recordings (not distributed) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

The weights are trained on the [WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP)
Luganda ASR recordings (`lug_asr`, CC BY-SA 4.0), so they are CC BY-SA 4.0 too.
They are fine-tuned from [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny)
(Apache-2.0), whose notice is kept.

To redistribute the weights, include the CC BY-SA 4.0 licence, keep changes
under the same licence, and credit:

> Kintu-ASR-1.0 by Henry Hale, fine-tuned from Whisper-tiny by OpenAI
> (Apache-2.0), on Luganda recordings from WaxalNLP (Makerere University;
> CC BY-SA 4.0).

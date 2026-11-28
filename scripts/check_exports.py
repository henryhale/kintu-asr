"""Compare every export in a folder with the fp32 PyTorch model, and score each on an official split.

    python scripts/check_exports.py --dir runs/kintu-asr/export
    python scripts/check_exports.py --dir runs/kintu-asr/export --max-clips 50 --output checks.json

For each format: the largest logit difference from PyTorch fp32 and the share of frames with the
same best symbol, then WER/CER. The formats are read from config.json's `files` map.
Needs the [train] extra, plus [onnx] / [gguf] for those files.
"""

import argparse
import json
import os
import time

import numpy as np

from kintu_asr.data import AUDIO_COL, DATASET_CONFIG, DATASET_ID, TEXT_COL
from kintu_asr.evaluate import load_eval_clips, score_clips
from kintu_asr.audio import features
from kintu_asr.inference import onnx_predict, torch_predict
from kintu_asr.model import CONFIG_FILE, KintuCTC


def main():
    parser = argparse.ArgumentParser(description='Check Kintu ASR exports against PyTorch fp32.')
    parser.add_argument('--dir', required=True, help='export folder (config.json, model.safetensors, onnx/, gguf/)')
    parser.add_argument('--device', default='cpu', help='for the PyTorch and GGUF models')
    parser.add_argument('--dataset-id', default=DATASET_ID)
    parser.add_argument('--dataset-config', default=DATASET_CONFIG, help="'' for datasets without configs")
    parser.add_argument('--audio-col', default=AUDIO_COL)
    parser.add_argument('--text-col', default=TEXT_COL)
    parser.add_argument('--split', default='test', help="'auto' tries test, validation, dev; 'none' skips scoring")
    parser.add_argument('--max-clips', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', default=None, help='write the results to this JSON file')
    args = parser.parse_args()

    with open(os.path.join(args.dir, CONFIG_FILE), encoding='utf-8') as f:
        files = json.load(f).get('files', {})
    model = KintuCTC.from_pretrained(args.dir)
    vocab, base_model = model.vocab, model.base_model

    formats = {'PyTorch fp32 (safetensors)': torch_predict(model, args.device)}
    for key, rel in files.items():
        path = os.path.join(args.dir, rel)
        if key.startswith('onnx_') and os.path.exists(path):
            formats[f'ONNX {key[5:]}'] = onnx_predict(path)
        elif key.startswith('gguf_') and os.path.exists(path):
            from kintu_asr.export.gguf import load_gguf_model

            formats[f'GGUF {key[5:]}'] = torch_predict(load_gguf_model(path, vocab, base_model), args.device)

    split, clips = (None, []) if args.split == 'none' else load_eval_clips(
        None if args.split == 'auto' else args.split, args.max_clips, args.dataset_id, args.dataset_config,
        args.audio_col, args.text_col)

    # compare every format's logits with pytorch fp32 on the same audio
    if clips:
        probe_audio = [a for a, _ in clips[:8]]
    else:
        rng = np.random.default_rng(0)
        probe_audio = [rng.standard_normal(16000 * s).astype(np.float32) * 0.05 for s in (3, 7, 12)]
    probe = features(probe_audio, base_model=base_model)
    reference = formats['PyTorch fp32 (safetensors)'](probe)
    consistency = {}
    for name, predict in formats.items():
        out = predict(probe)
        consistency[name] = {
            'max_abs_logit_diff': float(np.abs(out - reference).max()),
            'frame_argmax_agreement': float((out.argmax(-1) == reference.argmax(-1)).mean()),
        }
        c = consistency[name]
        print(f'{name:28s} max |logit diff| {c["max_abs_logit_diff"]:.2e} | '
              f'same best symbol on {100 * c["frame_argmax_agreement"]:.2f}% of frames')

    # score every format on the same clips
    scores = {}
    if clips:
        print(f'\nscoring every format on {len(clips)} clips of the {split!r} split')
        for name, predict in formats.items():
            t0 = time.time()
            wer, cer, _ = score_clips(predict, clips, vocab, args.batch_size, base_model)
            scores[name] = {'wer': wer, 'cer': cer}
            print(f'{name:28s} WER {wer * 100:5.1f}% | CER {cer * 100:5.1f}% | {time.time() - t0:.0f} s')

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'dir': args.dir,
                'dataset': {'id': args.dataset_id, 'config': args.dataset_config, 'split': split},
                'clips': len(clips),
                'consistency_vs_pytorch_fp32': consistency,
                'scores': scores,
            }, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()

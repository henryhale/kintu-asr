"""WER/CER of a model on an official split of the dataset (never the train split).

    python scripts/evaluate.py --split test --max-clips 100
    python scripts/evaluate.py --model runs/kintu-asr/model.pt --device cuda
    python scripts/evaluate.py --backend onnx --onnx-file onnx/model_q4.onnx

Needs the [train] extra (and [onnx] or [gguf] for those backends).
"""

import argparse
import json

from kintu_asr.data import AUDIO_COL, DATASET_CONFIG, DATASET_ID, TEXT_COL
from kintu_asr.evaluate import load_eval_clips, score_clips
from kintu_asr.inference import DEFAULT_GGUF_FILE, DEFAULT_MODEL, DEFAULT_ONNX_FILE, Transcriber


def main():
    parser = argparse.ArgumentParser(description='Evaluate Kintu ASR on an official dataset split.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Hub repo id, local folder or .pt checkpoint')
    parser.add_argument('--backend', choices=['torch', 'onnx', 'gguf'], default='torch')
    parser.add_argument('--onnx-file', default=DEFAULT_ONNX_FILE)
    parser.add_argument('--gguf-file', default=DEFAULT_GGUF_FILE)
    parser.add_argument('--device', default='cpu', help='torch and gguf backends, e.g. cuda')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--dataset-id', default=DATASET_ID)
    parser.add_argument('--dataset-config', default=DATASET_CONFIG, help="'' for datasets without configs")
    parser.add_argument('--audio-col', default=AUDIO_COL)
    parser.add_argument('--text-col', default=TEXT_COL)
    parser.add_argument('--split', default='test', help="'auto' tries test, validation, dev")
    parser.add_argument('--max-clips', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--examples', type=int, default=3, help='reference/hypothesis pairs to print')
    parser.add_argument('--output', default=None, help='write the results to this JSON file')
    args = parser.parse_args()

    asr = Transcriber(args.model, args.backend, args.onnx_file, args.device, args.revision,
                      gguf_file=args.gguf_file)
    split, clips = load_eval_clips(None if args.split == 'auto' else args.split, args.max_clips,
                                   args.dataset_id, args.dataset_config, args.audio_col, args.text_col)
    if not clips:
        raise SystemExit('no labeled clips to score')
    wer, cer, pairs = score_clips(asr.logits, clips, asr.vocab, args.batch_size, asr.base_model)

    print(f'{split} split, {len(pairs)} clips: WER {wer * 100:.1f}% | CER {cer * 100:.1f}%')
    for r, h in pairs[:args.examples]:
        print('REF:', r)
        print('HYP:', h)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'model': args.model, 'backend': args.backend,
                'onnx_file': args.onnx_file if args.backend == 'onnx' else None,
                'dataset': {'id': args.dataset_id, 'config': args.dataset_config, 'split': split},
                'clips': len(pairs), 'wer': wer, 'cer': cer,
                'examples': [{'reference': r, 'hypothesis': h} for r, h in pairs[:args.examples]],
            }, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()

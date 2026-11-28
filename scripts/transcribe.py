"""Transcribe audio files of any length.

    python scripts/transcribe.py clip.wav
    python scripts/transcribe.py --backend onnx a.wav b.mp3
    python scripts/transcribe.py --backend gguf --gguf-file gguf/model-q4_0.gguf clip.wav
    python scripts/transcribe.py --model runs/kintu-asr/model.pt clip.wav
"""

import argparse

from kintu_asr.inference import DEFAULT_GGUF_FILE, DEFAULT_MODEL, DEFAULT_ONNX_FILE, Transcriber


def main():
    parser = argparse.ArgumentParser(description='Transcribe Luganda audio with Kintu ASR.')
    parser.add_argument('audio', nargs='+', help='audio files (any format librosa reads)')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Hub repo id, local folder or .pt checkpoint')
    parser.add_argument('--backend', choices=['torch', 'onnx', 'gguf'], default='torch')
    parser.add_argument('--onnx-file', default=DEFAULT_ONNX_FILE)
    parser.add_argument('--gguf-file', default=DEFAULT_GGUF_FILE)
    parser.add_argument('--device', default='cpu', help='torch and gguf backends, e.g. cuda')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--chunk-sec', type=float, default=30.0)
    parser.add_argument('--stride-sec', type=float, default=4.0)
    parser.add_argument('--batch-size', type=int, default=16, help='windows per forward pass')
    args = parser.parse_args()

    asr = Transcriber(args.model, args.backend, args.onnx_file, args.device, args.revision,
                      args.chunk_sec, args.stride_sec, args.gguf_file)
    texts = asr.transcribe_files(args.audio, args.batch_size)
    if len(args.audio) == 1:
        print(texts[0])
    else:
        for path, text in zip(args.audio, texts):
            print(f'{path}\t{text}')


if __name__ == '__main__':
    main()

"""Export a trained model to GGUF: gguf/model-f16.gguf, gguf/model-q8_0.gguf, gguf/model-q4_0.gguf.

    python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export
    python scripts/export_gguf.py --model runs/kintu-asr/model.pt --out-dir export --types q8_0

Each file is read back to check its tensor names. The folder also gets model.safetensors,
config.json and vocab.json if missing, and config.json lists the files. Needs the [gguf] extra.
"""

import argparse
import os

from kintu_asr.export import ensure_pretrained, register_files
from kintu_asr.export.gguf import GGUF_TYPES, gguf_file, read_gguf_state_dict, write_gguf
from kintu_asr.model import KintuCTC


def main():
    parser = argparse.ArgumentParser(description='Export Kintu ASR to GGUF.')
    parser.add_argument('--model', required=True, help='.pt checkpoint, local folder or Hub repo id')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--types', default=','.join(GGUF_TYPES), help=f'comma-separated, from {GGUF_TYPES}')
    parser.add_argument('--name', default='Kintu-ASR-1.0', help='model name stored in the files (general.name)')
    parser.add_argument('--license', default=None, help='stored as general.license when given')
    args = parser.parse_args()

    types = [t.strip() for t in args.types.split(',') if t.strip()]
    unknown = set(types) - set(GGUF_TYPES)
    if unknown:
        parser.error(f'unknown types {sorted(unknown)}; choose from {GGUF_TYPES}')

    model = KintuCTC.from_pretrained(args.model)
    ensure_pretrained(model, args.out_dir)
    expected = set(model.state_dict())
    written = {}
    for t in types:
        path = os.path.join(args.out_dir, gguf_file(t))
        write_gguf(model, path, t, args.name, args.license)
        if set(read_gguf_state_dict(path)) != expected:
            raise SystemExit(f'{path}: tensor names differ after reading back')
        written[f'gguf_{t}'] = gguf_file(t)
        print('wrote', path)
    register_files(args.out_dir, written)


if __name__ == '__main__':
    main()

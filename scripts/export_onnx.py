"""Export a trained model to ONNX: onnx/model_fp32.onnx, onnx/model_int8.onnx, onnx/model_q4.onnx.

    python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir runs/kintu-asr/export
    python scripts/export_onnx.py --model runs/kintu-asr/model.pt --out-dir export --types fp32,int8

The fp32 file is always written (the quantized files are made from it). The folder also gets
model.safetensors, config.json and vocab.json if missing, and config.json lists the files.
Needs the [onnx] extra.
"""

import argparse
import os

from kintu_asr.export import ensure_pretrained, register_files
from kintu_asr.export.onnx import ONNX_TYPES, export_onnx, onnx_file, quantize_int8, quantize_q4
from kintu_asr.model import KintuCTC


def main():
    parser = argparse.ArgumentParser(description='Export Kintu ASR to ONNX.')
    parser.add_argument('--model', required=True, help='.pt checkpoint, local folder or Hub repo id')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--types', default=','.join(ONNX_TYPES), help=f'comma-separated, from {ONNX_TYPES}')
    args = parser.parse_args()

    types = [t.strip() for t in args.types.split(',') if t.strip()]
    unknown = set(types) - set(ONNX_TYPES)
    if unknown:
        parser.error(f'unknown types {sorted(unknown)}; choose from {ONNX_TYPES}')

    model = KintuCTC.from_pretrained(args.model)
    ensure_pretrained(model, args.out_dir)
    path = lambda t: os.path.join(args.out_dir, onnx_file(t))

    export_onnx(model, path('fp32'))
    written = {'fp32': onnx_file('fp32')}
    print('wrote', path('fp32'))
    for t, quantize in [('int8', quantize_int8), ('q4', quantize_q4)]:
        if t in types:
            quantize(path('fp32'), path(t))
            written[t] = onnx_file(t)
            print('wrote', path(t))
    register_files(args.out_dir, {f'onnx_{t}': f for t, f in written.items()})


if __name__ == '__main__':
    main()

"""Train Kintu ASR. Every TrainConfig field is a flag, e.g.

    python scripts/train.py --train-hours 20 --max-steps 2500 --out-dir runs/kintu-asr
    python scripts/train.py --no-freeze-conv --encoder-lr 5e-5

Writes model.pt, model/, train_config.json and results.json to --out-dir.
"""

import argparse
import dataclasses

from kintu_asr.train import TrainConfig, train


def main():
    parser = argparse.ArgumentParser(description='Train Kintu ASR (Whisper-tiny encoder + CTC).')
    for field in dataclasses.fields(TrainConfig):
        flag = '--' + field.name.replace('_', '-')
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, type=type(field.default), default=field.default)
    train(TrainConfig(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()

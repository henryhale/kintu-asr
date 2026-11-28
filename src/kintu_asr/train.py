"""Fine-tune the Whisper-tiny encoder with a CTC head. Needs the [train] extra.

train(cfg) runs everything: sample the data, build the alphabet, train with validation every
eval_every steps, keep the best checkpoint by WER, then score it on the held-out test split.
Files written to cfg.out_dir:
  train_config.json  the TrainConfig used
  model.pt           best checkpoint by validation WER (model.save_checkpoint format)
  model/             the same weights as model.safetensors + config.json + vocab.json
  results.json       validation and test WER/CER, split sizes, training time
"""

import json
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .audio import BASE_MODEL
from .data import AUDIO_COL, DATASET_CONFIG, DATASET_ID, TEXT_COL, Collator, make_splits, sample_hours
from .evaluate import evaluate_dataset
from .model import KintuCTC, save_checkpoint
from .text import BLANK_ID, BLANK_TOKEN, char_counts


@dataclass
class TrainConfig:
    # data
    dataset_id: str = DATASET_ID
    dataset_config: str = DATASET_CONFIG
    audio_col: str = AUDIO_COL
    text_col: str = TEXT_COL
    train_hours: float = 20.0       # hours of the train split to sample; only these clips are downloaded
    val_fraction: float = 0.05      # carved out of the sampled clips
    test_fraction: float = 0.05
    # model
    base_model: str = BASE_MODEL
    freeze_conv: bool = True        # keep Whisper's two input convolutions fixed
    dropout: float = 0.1
    # training
    encoder_lr: float = 1e-4        # the pretrained encoder
    head_lr: float = 1e-3           # the new CTC layer, trained from scratch
    weight_decay: float = 0.01
    warmup_steps: int = 250
    max_steps: int = 2500           # ~50 epochs of 20 h at batch 64
    batch_size: int = 64            # global batch, split evenly across the GPUs
    spec_augment: bool = True
    log_every: int = 100
    eval_every: int = 250
    eval_max_clips: int = 200       # validation clips scored during training (full test split at the end)
    eval_batch_size: int = 32
    num_workers: int = 4
    seed: int = 42
    out_dir: str = 'runs/kintu-asr'


def _write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def train(cfg: TrainConfig) -> dict:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    _write_json(os.path.join(cfg.out_dir, 'train_config.json'), asdict(cfg))

    # sample the data and carve out validation and test
    sampled = sample_hours(cfg.train_hours, cfg.dataset_id, cfg.dataset_config, seed=cfg.seed,
                           audio_col=cfg.audio_col, text_col=cfg.text_col)
    train_ds, val_ds, test_ds = make_splits(sampled, cfg.val_fraction, cfg.test_fraction, cfg.seed, cfg.audio_col)
    del sampled
    print(f'train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)} clips')

    # alphabet: the ctc blank plus every character of the normalized training transcripts
    counts = char_counts(train_ds[cfg.text_col])
    vocab = [BLANK_TOKEN] + sorted(counts)
    print(f'{len(vocab)} symbols:', ''.join(vocab[1:]))
    print('rarest:', sorted(counts.items(), key=lambda kv: kv[1])[:10])

    # build the model and spread it over every visible gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_amp = device == 'cuda'
    n_gpus = torch.cuda.device_count()
    print('GPUs:', n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
    assert cfg.batch_size % max(1, n_gpus) == 0, 'batch_size must divide evenly across the GPUs'

    core = KintuCTC.from_whisper(vocab, cfg.base_model, cfg.freeze_conv, cfg.dropout).to(device)
    core.amp = use_amp
    model = nn.DataParallel(core) if n_gpus > 1 else core  # `core` is used for eval and saving
    total = sum(p.numel() for p in core.parameters())
    trainable = sum(p.numel() for p in core.parameters() if p.requires_grad)
    print(f'total params: {total / 1e6:.2f}M | trainable: {trainable / 1e6:.2f}M')

    collate = Collator(vocab, train=True, augment=cfg.spec_augment, audio_col=cfg.audio_col,
                       text_col=cfg.text_col, base_model=cfg.base_model)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        num_workers=cfg.num_workers, collate_fn=collate,
        persistent_workers=cfg.num_workers > 0, pin_memory=use_amp,
    )
    print(f'batches per epoch: {len(train_loader)} | epochs: {cfg.max_steps / len(train_loader):.1f}')

    # the new head gets a higher learning rate than the pretrained encoder
    from transformers import get_cosine_schedule_with_warmup

    encoder_params = [p for p in core.encoder.parameters() if p.requires_grad]
    head_params = list(core.head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': cfg.encoder_lr},
        {'params': head_params, 'lr': cfg.head_lr},
    ], weight_decay=cfg.weight_decay)
    params = encoder_params + head_params
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.warmup_steps, cfg.max_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    ctc_loss = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

    def validate():
        return evaluate_dataset(core, val_ds, device, cfg.eval_max_clips, cfg.eval_batch_size,
                                cfg.num_workers, cfg.seed, cfg.audio_col, cfg.text_col)

    # train, validating every eval_every steps and keeping the best checkpoint by wer
    best_path = os.path.join(cfg.out_dir, 'model.pt')
    best_wer, step, running = float('inf'), 0, 0.0
    model.train()
    t0 = time.time()
    while step < cfg.max_steps:
        for feats, out_lens, targets, target_lens, _ in train_loader:
            feats = feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(feats)
            log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # (T, B, vocab)
            loss = ctc_loss(log_probs, targets, out_lens, target_lens)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1
            running += loss.item()
            if step % cfg.log_every == 0:
                mins = (time.time() - t0) / 60
                print(f'step {step}/{cfg.max_steps} | loss {running / cfg.log_every:.3f} | '
                      f'lr {scheduler.get_last_lr()[0]:.2e} | {mins:.1f} min')
                running = 0.0

            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                wer, cer, pairs = validate()
                print(f'>>> step {step}: val WER {wer * 100:.1f}% | CER {cer * 100:.1f}%')
                for r, h in pairs[:3]:
                    print('   REF:', r)
                    print('   HYP:', h)
                if wer < best_wer:
                    best_wer = wer
                    save_checkpoint(core, best_path)
                    print(f'   saved new best ({wer * 100:.1f}% WER)')
                model.train()

            if step >= cfg.max_steps:
                break
    train_minutes = (time.time() - t0) / 60
    print(f'Done in {train_minutes:.1f} min. Best val WER: {best_wer * 100:.1f}%')

    # score the best checkpoint on the full held-out test split
    core.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)['model'])
    wer, cer, pairs = evaluate_dataset(core, test_ds, device, None, cfg.eval_batch_size,
                                       cfg.num_workers, cfg.seed, cfg.audio_col, cfg.text_col)
    print(f'TEST WER: {wer * 100:.1f}% | CER: {cer * 100:.1f}% on {len(pairs)} clips')
    for r, h in pairs[:5]:
        print('REF:', r)
        print('HYP:', h)
        print()

    core.save_pretrained(os.path.join(cfg.out_dir, 'model'))
    results = {
        'best_val_wer': best_wer,
        'test_wer': wer,
        'test_cer': cer,
        'test_clips': len(pairs),
        'clips': {'train': len(train_ds), 'val': len(val_ds), 'test': len(test_ds)},
        'vocab': vocab,
        'steps': step,
        'train_minutes': round(train_minutes, 1),
        'examples': [{'reference': r, 'hypothesis': h} for r, h in pairs[:5]],
    }
    _write_json(os.path.join(cfg.out_dir, 'results.json'), results)
    return results

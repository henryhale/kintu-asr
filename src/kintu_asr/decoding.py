"""Greedy CTC decoding."""

from collections.abc import Sequence

import numpy as np

from .text import BLANK_ID


def ctc_greedy(logits, n_frames: Sequence[int], vocab: Sequence[str], blank: int = BLANK_ID) -> list[str]:
    """Best symbol per frame over the valid frames, repeats merged, blanks removed.

    logits: (batch, frames, vocab) as a NumPy array or a torch tensor (any device).
    n_frames: valid frames per clip, see audio.valid_frames.
    """
    if hasattr(logits, 'detach'):  # torch: take the argmax on its device, move only the ids
        best = logits.detach().argmax(-1).cpu().numpy()
    else:
        best = np.asarray(logits).argmax(-1)
    return [ctc_collapse(row[:int(n)], vocab, blank) for row, n in zip(best, n_frames)]


def ctc_collapse(ids, vocab: Sequence[str], blank: int = BLANK_ID) -> str:
    """Per-frame symbol ids -> text: repeats merged, blanks removed, spaces collapsed."""
    chars, prev = [], blank
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            chars.append(vocab[i])
        prev = i
    return ' '.join(''.join(chars).split())

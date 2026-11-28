"""Text normalization and the character alphabet."""

import unicodedata
from collections import Counter
from collections.abc import Iterable

BLANK_ID = 0
BLANK_TOKEN = '<blank>'
APOS = "'"
_APOS_TABLE = str.maketrans({c: APOS for c in '‘’ʼ`´'})
TEXT_NORMALIZATION = "NFC, lowercase, apostrophe variants -> ', ng' -> ŋ, other punctuation -> space"


def normalize(text: str, unify_ng: bool = True) -> str:
    """NFC, lowercase, one apostrophe style, ng' -> ŋ, other punctuation -> space."""
    text = unicodedata.normalize('NFC', str(text)).lower().translate(_APOS_TABLE)
    if unify_ng:
        text = text.replace('ng' + APOS, 'ŋ')
    text = ''.join(c if (c.isalnum() or c == APOS) else ' ' for c in text)
    return ' '.join(text.split())


def char_counts(texts: Iterable[str]) -> Counter:
    """Character counts over the normalized texts."""
    counts = Counter()
    for t in texts:
        counts.update(normalize(t))
    return counts


def build_vocab(texts: Iterable[str]) -> list[str]:
    """The CTC blank followed by every character seen in the normalized texts, sorted."""
    return [BLANK_TOKEN] + sorted(char_counts(texts))


def encode(text: str, char_ids: dict[str, int]) -> list[int]:
    """Ids of an already normalized text; characters outside the alphabet are dropped."""
    return [char_ids[c] for c in text if c in char_ids]

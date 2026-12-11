"""Deterministic, dependency-free syllable counting.

The counter is a documented approximation, not a pronunciation dictionary.  It
is deliberately bundled instead of calling an online pronunciation source so
that feature extraction remains reproducible and offline.
"""

from __future__ import annotations

import re

_VOWEL_GROUP = re.compile(r"[aeiouy]+")
_VOWELS = frozenset("aeiouy")
_NON_ALPHA = re.compile(r"[^a-z]")


def count_syllables(word: str) -> int:
    """Estimate the number of syllables in an English word.

    Rules:
    - count vowel groups (``aeiouy``);
    - subtract a silent trailing ``e`` unless the word ends in ``ee``/``ye``;
    - add a syllable for consonant + ``le`` endings (e.g. ``table``);
    - every non-empty alphabetic word receives at least one syllable.

    The result is stable across platforms and does not require NLTK data.
    """

    cleaned = _NON_ALPHA.sub("", word.lower())
    if not cleaned:
        return 0

    syllables = len(_VOWEL_GROUP.findall(cleaned))
    if cleaned.endswith("e") and not cleaned.endswith(("ee", "ye")) and syllables > 1:
        syllables -= 1
    if (
        cleaned.endswith("le")
        and len(cleaned) > 2
        and cleaned[-3] not in _VOWELS
    ):
        syllables += 1
    return max(1, syllables)


def is_complex_word(word: str) -> bool:
    """Gunning Fog proxy: a word with three or more estimated syllables."""

    return count_syllables(word) >= 3

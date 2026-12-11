"""Deterministic statistical-linguistic feature extraction.

Every feature is defined in :mod:`academic_stats.definitions`.  This module only
implements the measurements; it never produces an authorship or AI-origin
label.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

import numpy as np
import spacy
from scipy.stats import kurtosis, skew

from .definitions import FEATURE_NAMES
from .syllables import count_syllables

# Fixed closed-class list.  It is intentionally bundled (rather than using
# spaCy stop words) so the lexical baseline does not change with the model.
FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "while", "because",
        "as", "of", "at", "by", "for", "with", "about", "against", "between",
        "into", "through", "during", "before", "after", "above", "below",
        "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when", "where",
        "why", "how", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "nor", "not", "only", "own", "same",
        "so", "than", "too", "very", "can", "will", "just", "should", "could",
        "would", "may", "might", "must", "do", "does", "did", "have", "has",
        "had", "is", "am", "are", "was", "were", "be", "been", "being",
        "this", "that", "these", "those", "i", "we", "you", "he", "she", "it",
        "they", "them", "their", "our", "your", "its", "which", "who", "whom",
        "what", "whose",
    }
)

PUNCTUATION_MARKS: tuple[str, ...] = (
    ",", ";", ":", ".", "!", "?", "-", "–", "—", "(", ")", "[", "]",
)

_SUBORDINATE_DEPS = frozenset(
    {
        "advcl", "ccomp", "xcomp", "acl", "relcl", "csubj",
        "csubjpass", "csubj:pass", "acl:relcl",
    }
)
_PASSIVE_DEPS = frozenset({"nsubjpass", "auxpass", "nsubj:pass", "aux:pass"})

_POS_LABELS: tuple[tuple[str, str], ...] = (
    ("pos_noun_ratio", "NOUN"),
    ("pos_verb_ratio", "VERB"),
    ("pos_adj_ratio", "ADJ"),
    ("pos_adv_ratio", "ADV"),
    ("pos_adp_ratio", "ADP"),
    ("pos_det_ratio", "DET"),
    ("pos_pron_ratio", "PRON"),
    ("pos_aux_ratio", "AUX"),
    ("pos_sconj_ratio", "SCONJ"),
    ("pos_cconj_ratio", "CCONJ"),
)

_GROWTH_FRACTIONS: tuple[tuple[str, float], ...] = (
    ("vocab_growth_25pct", 0.25),
    ("vocab_growth_50pct", 0.50),
    ("vocab_growth_75pct", 0.75),
)


def load_nlp(model_name: str = "en_core_web_sm"):
    """Load a spaCy pipeline, falling back to a blank sentence segmenter.

    The fallback keeps lexical, sentence, punctuation, and readability
    features available; POS and dependency features become NaN and are reported
    as missing by the experiment runner.
    """

    try:
        return spacy.load(model_name)
    except OSError:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0:
        return math.nan
    probabilities = np.fromiter(counter.values(), dtype=float) / total
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log2(probabilities)).sum())


def _mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return math.nan
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens)
    values = [
        len(set(tokens[i : i + window])) / window
        for i in range(len(tokens) - window + 1)
    ]
    return float(np.mean(values))


def _mtld_one_direction(tokens: list[str], threshold: float = 0.72) -> float:
    if not tokens:
        return math.nan
    factors = 0.0
    types: set[str] = set()
    token_count = 0
    for token in tokens:
        token_count += 1
        types.add(token)
        if len(types) / token_count <= threshold:
            factors += 1.0
            types = set()
            token_count = 0
    if token_count:
        final_ttr = len(types) / token_count
        if final_ttr < 1.0:
            factors += (1.0 - final_ttr) / (1.0 - threshold)
    return len(tokens) / factors if factors > 0 else float(len(tokens))


def _mtld(tokens: list[str]) -> float:
    if len(tokens) < 50:
        return math.nan
    forward = _mtld_one_direction(tokens)
    backward = _mtld_one_direction(list(reversed(tokens)))
    return float((forward + backward) / 2)


def _hdd(tokens: list[str], sample_size: int = 42) -> float:
    """Hypergeometric distribution D (HD-D)."""

    total = len(tokens)
    if total < sample_size:
        return math.nan
    frequencies = Counter(tokens).values()
    denominator = math.comb(total, sample_size)
    expected_types = 0.0
    for frequency in frequencies:
        if total - frequency < sample_size:
            probability_absent = 0.0
        else:
            probability_absent = (
                math.comb(total - frequency, sample_size) / denominator
            )
        expected_types += 1.0 - probability_absent
    return float(min(1.0, max(0.0, expected_types / sample_size)))


def _safe_skew(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    if len(array) < 3 or float(np.std(array)) == 0.0:
        return math.nan
    return float(skew(array, bias=False))


def _safe_kurtosis(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    if len(array) < 4 or float(np.std(array)) == 0.0:
        return math.nan
    return float(kurtosis(array, fisher=True, bias=False))


def _growth_ratio(tokens: list[str], fraction: float) -> float:
    if not tokens:
        return math.nan
    cutoff = max(1, int(len(tokens) * fraction))
    prefix = tokens[:cutoff]
    return len(set(prefix)) / len(prefix)


def _dependency_depth(token) -> int:
    depth = 0
    current = token
    seen: set[int] = set()
    while current.head.i != current.i:
        if current.i in seen or depth > 100:
            break
        seen.add(current.i)
        current = current.head
        depth += 1
    return depth


def analyze_document(doc) -> dict[str, float]:
    """Compute all registry features from one parsed spaCy ``Doc``."""

    text = doc.text
    out: dict[str, float] = {name: math.nan for name in FEATURE_NAMES}

    words = [token.text.lower() for token in doc if token.is_alpha]
    n_words = len(words)
    counts = Counter(words)
    type_count = len(counts)
    sentences = [
        sentence for sentence in doc.sents
        if any(token.is_alpha for token in sentence)
    ]
    n_sentences = len(sentences)
    sentence_lengths = [
        sum(1 for token in sentence if token.is_alpha) for sentence in sentences
    ]

    out["word_count"] = float(n_words)
    out["type_count"] = float(type_count)
    out["sentence_count"] = float(n_sentences)

    # ---------------------------------------------------------------- lexical
    if n_words:
        out["ttr"] = type_count / n_words
        out["mattr_50"] = _mattr(words, 50)
        out["mtld"] = _mtld(words)
        out["hdd_42"] = _hdd(words, 42)
        out["hapax_ratio"] = (
            sum(1 for value in counts.values() if value == 1) / type_count
            if type_count else math.nan
        )
        out["mean_word_length"] = float(np.mean([len(word) for word in words]))
        out["function_word_ratio"] = (
            sum(1 for word in words if word in FUNCTION_WORDS) / n_words
        )
        out["rare_word_token_ratio"] = (
            sum(1 for word in words if counts[word] <= 2) / n_words
        )
        out["unigram_entropy_bits"] = _entropy(counts)

        # ---------------------------------------------------- probabilistic
        if n_words >= 2:
            out["bigram_entropy_bits"] = _entropy(
                Counter(zip(words, words[1:], strict=False))
            )
        trigrams = list(zip(words, words[1:], words[2:], strict=False))
        if trigrams:
            out["trigram_repetition_ratio"] = (
                1.0 - len(set(trigrams)) / len(trigrams)
            )
        if type_count >= 3:
            out["token_frequency_skewness"] = _safe_skew(counts.values())
        for name, fraction in _GROWTH_FRACTIONS:
            out[name] = _growth_ratio(words, fraction)

    # --------------------------------------------------------------- sentence
    if sentence_lengths:
        lengths = np.asarray(sentence_lengths, dtype=float)
        mean_length = float(np.mean(lengths))
        out["sentence_length_mean"] = mean_length
        out["sentence_length_median"] = float(np.median(lengths))
        out["sentence_length_min"] = float(np.min(lengths))
        out["sentence_length_max"] = float(np.max(lengths))
        out["sentence_length_p10"] = float(np.quantile(lengths, 0.10))
        out["sentence_length_p25"] = float(np.quantile(lengths, 0.25))
        out["sentence_length_p75"] = float(np.quantile(lengths, 0.75))
        out["sentence_length_p90"] = float(np.quantile(lengths, 0.90))
        out["sentence_length_skew"] = _safe_skew(lengths)
        out["sentence_length_kurtosis"] = _safe_kurtosis(lengths)
        if len(lengths) > 1:
            sd = float(np.std(lengths, ddof=1))
            out["sentence_length_sd"] = sd
            if mean_length > 0:
                out["sentence_length_cv"] = sd / mean_length

    # ----------------------------------------------------------------- syntax
    pos_counts = Counter(
        token.pos_ for token in doc if token.is_alpha and token.pos_
    )
    if pos_counts and n_words:
        for feature_name, pos_label in _POS_LABELS:
            out[feature_name] = pos_counts[pos_label] / n_words

    parsed = [token for token in doc if token.is_alpha and token.dep_]
    if parsed:
        distances = [
            abs(token.i - token.head.i)
            for token in parsed
            if token.head.i != token.i
        ]
        depths = [_dependency_depth(token) for token in parsed]
        out["mean_dependency_distance"] = (
            float(np.mean(distances)) if distances else math.nan
        )
        out["mean_dependency_depth"] = float(np.mean(depths))
        out["max_dependency_depth"] = float(np.max(depths))
        out["subordination_ratio"] = (
            sum(1 for token in parsed if token.dep_ in _SUBORDINATE_DEPS)
            / len(parsed)
        )
        out["passive_voice_ratio"] = (
            sum(1 for token in parsed if token.dep_ in _PASSIVE_DEPS)
            / len(parsed)
        )

    # ------------------------------------------------------------ punctuation
    if n_words:
        punctuation_counts = {mark: text.count(mark) for mark in PUNCTUATION_MARKS}
        out["comma_per_1k"] = 1000.0 * punctuation_counts[","] / n_words
        out["semicolon_per_1k"] = 1000.0 * punctuation_counts[";"] / n_words
        out["colon_per_1k"] = 1000.0 * punctuation_counts[":"] / n_words
        out["dash_per_1k"] = (
            1000.0
            * (
                punctuation_counts["-"]
                + punctuation_counts["–"]
                + punctuation_counts["—"]
            )
            / n_words
        )
        out["parentheses_per_1k"] = (
            1000.0
            * (punctuation_counts["("] + punctuation_counts[")"])
            / n_words
        )
        out["punctuation_diversity"] = (
            sum(1 for count in punctuation_counts.values() if count > 0)
            / len(PUNCTUATION_MARKS)
        )

    # ------------------------------------------------------------- readability
    if n_words and n_sentences:
        syllable_counts = [count_syllables(word) for word in words]
        total_syllables = sum(syllable_counts)
        syllables_per_word = total_syllables / n_words
        words_per_sentence = n_words / n_sentences
        complex_words = sum(1 for value in syllable_counts if value >= 3)

        out["syllables_per_word"] = syllables_per_word
        out["flesch_reading_ease"] = (
            206.835
            - 1.015 * words_per_sentence
            - 84.6 * syllables_per_word
        )
        out["flesch_kincaid_grade"] = (
            0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
        )
        out["gunning_fog"] = 0.4 * (
            words_per_sentence + 100.0 * complex_words / n_words
        )

    return out


def extract_features(text: str, nlp) -> dict[str, float]:
    """Parse ``text`` and return the full registry feature mapping."""

    return analyze_document(nlp(text))


def values_equal(left: float, right: float, tolerance: float = 0.0) -> bool:
    """NaN-aware numeric equality used by the reproducibility experiment."""

    left_nan = isinstance(left, float) and math.isnan(left)
    right_nan = isinstance(right, float) and math.isnan(right)
    if left_nan or right_nan:
        return left_nan and right_nan
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)

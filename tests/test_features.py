from __future__ import annotations

import math
from collections import Counter

import pytest

from academic_stats.definitions import FEATURE_NAMES
from academic_stats.features import (
    _entropy,
    _hdd,
    _mattr,
    _mtld,
    extract_features,
    values_equal,
)

SIMPLE_TEXT = "Cats chase mice. Dogs chase cats."


def test_registry_keys_are_exactly_extracted(blank_nlp):
    features = extract_features(SIMPLE_TEXT, blank_nlp)
    assert set(features) == set(FEATURE_NAMES)


def test_empty_text(blank_nlp):
    features = extract_features("", blank_nlp)
    assert features["word_count"] == 0
    assert features["sentence_count"] == 0
    assert math.isnan(features["ttr"])
    assert math.isnan(features["flesch_reading_ease"])


def test_basic_counts_and_sentence_stats(blank_nlp):
    features = extract_features(SIMPLE_TEXT, blank_nlp)
    assert features["word_count"] == 6
    assert features["sentence_count"] == 2
    assert features["type_count"] == 4
    assert features["ttr"] == pytest.approx(4 / 6)
    assert features["sentence_length_mean"] == pytest.approx(3.0)
    assert features["sentence_length_sd"] == pytest.approx(0.0)
    assert features["sentence_length_cv"] == pytest.approx(0.0)
    assert math.isnan(features["sentence_length_skew"])
    assert math.isnan(features["mtld"])
    assert math.isnan(features["hdd_42"])


def test_mattr_known_values():
    repeating = ["a", "b", "c"] * 20
    assert _mattr(repeating, window=3) == pytest.approx(1.0)
    identical = ["a"] * 100
    assert _mattr(identical, window=50) == pytest.approx(1 / 50)
    short = ["a", "b", "a"]
    assert _mattr(short, window=50) == pytest.approx(2 / 3)


def test_mtld_separates_repetition_from_diversity():
    repetitive = ["the"] * 120
    diverse = [f"token{i}" for i in range(120)]
    assert _mtld(diverse) > _mtld(repetitive)
    assert math.isnan(_mtld(["one", "two", "three"]))


def test_hdd_bounds_and_direction():
    repetitive = ["the"] * 100
    diverse = [f"word{i}" for i in range(100)]
    repetitive_value = _hdd(repetitive, 42)
    diverse_value = _hdd(diverse, 42)
    assert 0.0 <= repetitive_value <= 1.0
    assert 0.0 <= diverse_value <= 1.0
    assert diverse_value > repetitive_value
    assert math.isnan(_hdd(["a"] * 20, 42))


def test_entropy_known_values():
    assert _entropy(Counter({"a": 1, "b": 1, "c": 1, "d": 1})) == pytest.approx(2.0)
    assert _entropy(Counter({"a": 9, "b": 1})) < 2.0
    assert math.isnan(_entropy(Counter()))


def test_punctuation_and_diversity(blank_nlp):
    text = "One, two; three: four (five) — six."
    features = extract_features(text, blank_nlp)
    assert features["word_count"] == 6
    assert features["comma_per_1k"] == pytest.approx(1000 / 6)
    assert features["semicolon_per_1k"] == pytest.approx(1000 / 6)
    assert features["colon_per_1k"] == pytest.approx(1000 / 6)
    assert features["parentheses_per_1k"] == pytest.approx(2000 / 6)
    assert features["dash_per_1k"] == pytest.approx(1000 / 6)
    assert features["punctuation_diversity"] == pytest.approx(7 / 13)


def test_function_and_rare_word_ratios(blank_nlp):
    functional = extract_features(
        "The cat and the dog are in the house.", blank_nlp
    )
    assert functional["function_word_ratio"] == pytest.approx(6 / 9)
    rare = extract_features("alpha beta gamma alpha beta alpha", blank_nlp)
    assert rare["rare_word_token_ratio"] == pytest.approx(0.5)


def test_readability_direction(blank_nlp):
    simple = extract_features("The cat sat on the mat.", blank_nlp)
    complex_text = (
        "Notwithstanding the aforementioned methodological considerations, "
        "the operationalization of multidimensional constructs necessitates "
        "careful validation."
    )
    complex_features = extract_features(complex_text, blank_nlp)
    assert simple["flesch_reading_ease"] > complex_features["flesch_reading_ease"]
    assert simple["flesch_kincaid_grade"] < complex_features["flesch_kincaid_grade"]
    assert simple["syllables_per_word"] < complex_features["syllables_per_word"]


def test_extraction_is_reproducible(blank_nlp):
    first = extract_features(SIMPLE_TEXT, blank_nlp)
    second = extract_features(SIMPLE_TEXT, blank_nlp)
    assert all(values_equal(first[name], second[name]) for name in FEATURE_NAMES)


def test_parser_features_available(parser_nlp):
    text = (
        "The experiment was conducted by the research team after the protocol "
        "was approved. The results were analyzed carefully."
    )
    features = extract_features(text, parser_nlp)
    assert features["pos_noun_ratio"] > 0
    assert features["pos_verb_ratio"] > 0
    assert features["mean_dependency_distance"] > 0
    assert features["max_dependency_depth"] >= 1
    assert features["passive_voice_ratio"] > 0
    assert 0 <= features["subordination_ratio"] <= 1


def test_blank_pipeline_marks_syntax_missing(blank_nlp):
    features = extract_features(SIMPLE_TEXT, blank_nlp)
    assert math.isnan(features["pos_noun_ratio"])
    assert math.isnan(features["mean_dependency_distance"])
    assert math.isnan(features["passive_voice_ratio"])

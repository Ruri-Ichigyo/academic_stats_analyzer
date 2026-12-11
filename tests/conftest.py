from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from academic_stats.features import load_nlp  # noqa: E402


@pytest.fixture(scope="session")
def blank_nlp():
    """A blank pipeline with a sentencizer; no model download required."""

    return load_nlp("__missing_spacy_model_for_tests__")


@pytest.fixture(scope="session")
def parser_nlp():
    nlp = load_nlp("en_core_web_sm")
    if "parser" not in getattr(nlp, "pipe_names", []):
        pytest.skip("en_core_web_sm is not installed")
    return nlp

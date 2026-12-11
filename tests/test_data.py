from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from academic_stats.data import (
    DataValidationError,
    document_key_series,
    load_features,
    load_manifest,
    resolve_text_path,
)

MANIFEST_ROWS = [
    {
        "doc_id": "doc_001",
        "text_path": "texts/one.txt",
        "author_id": "author_001",
        "source": "personal",
        "domain": "general",
        "section": "introduction",
        "license": "author_provided",
    }
]


def test_load_manifest_accepts_minimal_schema(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame(MANIFEST_ROWS).to_csv(path, index=False)
    frame = load_manifest(path)
    assert frame.loc[0, "doc_id"] == "doc_001"
    assert frame.loc[0, "section"] == "introduction"


def test_load_manifest_rejects_missing_column(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    frame = pd.DataFrame(MANIFEST_ROWS).drop(columns=["license"])
    frame.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="missing required columns"):
        load_manifest(path)


def test_load_manifest_rejects_duplicate_ids(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    frame = pd.DataFrame(MANIFEST_ROWS * 2)
    frame.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="must be unique"):
        load_manifest(path)


def test_load_manifest_rejects_empty_required_value(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    rows = [dict(MANIFEST_ROWS[0], author_id="")]
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="author_id"):
        load_manifest(path)


def test_load_features_preserves_string_ids_and_coerces_numbers(tmp_path: Path):
    path = tmp_path / "features.csv"
    pd.DataFrame(
        [
            {
                "doc_id": "001",
                "author_id": "a1",
                "section": "introduction",
                "word_count": "100",
                "ttr": "0.5",
                "mattr_50": "",
            }
        ]
    ).to_csv(path, index=False)
    frame = load_features(path)
    assert frame.loc[0, "doc_id"] == "001"
    assert frame.loc[0, "word_count"] == 100
    assert frame.loc[0, "ttr"] == pytest.approx(0.5)
    assert math.isnan(frame.loc[0, "mattr_50"])


def test_load_features_requires_word_count(tmp_path: Path):
    path = tmp_path / "features.csv"
    pd.DataFrame([{"doc_id": "a", "author_id": "a1", "ttr": 0.5}]).to_csv(
        path, index=False
    )
    with pytest.raises(DataValidationError, match="word_count"):
        load_features(path)


def test_document_key_falls_back_to_doc_id():
    frame = pd.DataFrame(
        {
            "doc_id": ["a", "b"],
            "document_id": ["paper", ""],
        }
    )
    keys = document_key_series(frame)
    assert list(keys) == ["paper", "b"]


def test_resolve_text_path_is_manifest_relative(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    resolved = resolve_text_path(manifest, "texts/a.txt")
    assert resolved == (tmp_path / "texts" / "a.txt").resolve()

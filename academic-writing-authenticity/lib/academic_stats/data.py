"""Manifest and feature-table loading with strict boundary validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .definitions import FEATURE_NAMES

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "text_path",
    "author_id",
    "source",
    "domain",
    "section",
    "license",
)
OPTIONAL_MANIFEST_COLUMNS: tuple[str, ...] = (
    "document_id",
    "version",
    "date",
    "language",
    "section_raw",
    "word_count",
    "split",
    "notes",
)
META_COLUMNS: tuple[str, ...] = REQUIRED_MANIFEST_COLUMNS + OPTIONAL_MANIFEST_COLUMNS
META_COLUMN_SET = frozenset(META_COLUMNS)
FEATURE_NAME_SET = frozenset(FEATURE_NAMES)


class DataValidationError(ValueError):
    """Raised when a manifest or feature table violates the schema."""


def available_feature_columns(df: pd.DataFrame) -> list[str]:
    """Registry features present in ``df``, in registry order."""

    return [name for name in FEATURE_NAMES if name in df.columns]


def coerce_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with registry feature columns coerced to numeric."""

    out = df.copy()
    for column in available_feature_columns(out):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load and validate a manifest CSV.

    All manifest fields are strings on purpose: identifiers such as ``001``
    must survive a round trip.  Empty required values and duplicate sample IDs
    are rejected with a message naming the offending rows.
    """

    manifest_path = Path(path)
    if not manifest_path.exists():
        raise DataValidationError(f"Manifest not found: {manifest_path}")
    frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]

    missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(
            f"Manifest is missing required columns: {missing}"
        )

    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()

    problems: list[str] = []
    for column in REQUIRED_MANIFEST_COLUMNS:
        empty = frame.index[frame[column] == ""].tolist()
        if empty:
            problems.append(f"{column}: empty in {len(empty)} row(s) {empty[:5]}")
    if problems:
        raise DataValidationError("Invalid manifest values -> " + "; ".join(problems))

    duplicated = frame.index[frame["doc_id"].duplicated()].tolist()
    if duplicated:
        raise DataValidationError(
            f"doc_id must be unique; duplicated rows: {duplicated[:5]}"
        )
    return frame


def load_features(path: str | Path) -> pd.DataFrame:
    """Load a feature CSV, preserving IDs and coercing registry features."""

    feature_path = Path(path)
    if not feature_path.exists():
        raise DataValidationError(f"Feature file not found: {feature_path}")
    frame = pd.read_csv(feature_path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]

    if "author_id" not in frame.columns:
        raise DataValidationError("Feature table has no author_id column.")
    if "word_count" not in frame.columns:
        raise DataValidationError("Feature table has no word_count column.")

    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    for column in META_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].replace({"nan": "", "None": ""})
    return coerce_feature_columns(frame)


def resolve_text_path(manifest_path: str | Path, text_path: str) -> Path:
    """Resolve a manifest text path relative to the manifest directory."""

    path = Path(text_path)
    if not path.is_absolute():
        path = Path(manifest_path).resolve().parent / path
    return path.resolve()


def read_text_file(path: str | Path) -> str:
    """Read a UTF-8 text file and normalise a leading BOM."""

    text_path = Path(path)
    try:
        text = text_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"File is not valid UTF-8: {text_path} ({exc})"
        ) from exc
    except OSError as exc:
        raise DataValidationError(f"Cannot read {text_path}: {exc}") from exc
    if not text.strip():
        raise DataValidationError(f"Text file is empty: {text_path}")
    return text


def document_key_series(df: pd.DataFrame) -> pd.Series:
    """Document-level key, falling back from ``document_id`` to ``doc_id``."""

    if "doc_id" not in df.columns:
        raise DataValidationError("Feature table has no doc_id column.")
    doc_ids = df["doc_id"].fillna("").astype(str)
    if "document_id" in df.columns:
        document_ids = df["document_id"].fillna("").astype(str).str.strip()
        return document_ids.where(document_ids.ne(""), doc_ids)
    return doc_ids


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, used to pin experiment inputs."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

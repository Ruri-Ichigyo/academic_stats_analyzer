"""Benchmark ingestion and synthetic fixture generation.

The repository does not bundle MGT-Academic, RAID, or MedAID-ML.  This module
provides schema-tolerant adapters for CSV, JSONL, JSON, and Parquet: a preset
lists candidate column names, and ``--column-map`` can pin the actual names for a
local copy.  Dataset licences
and access conditions remain the user's responsibility.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .corpus import clean_section_text, count_words
from .data import DataValidationError

BENCHMARK_SCHEMA = "academic-stats-benchmark-manifest/v1"
LABEL_MAP = {
    "human": "human",
    "human-written": "human",
    "human_written": "human",
    "real": "human",
    "original": "human",
    "authentic": "human",
    "0": "human",
    "0.0": "human",
    "false": "human",
    "ai": "ai",
    "ai-generated": "ai",
    "ai_generated": "ai",
    "machine": "ai",
    "machine-generated": "ai",
    "generated": "ai",
    "fake": "ai",
    "llm": "ai",
    "1": "ai",
    "1.0": "ai",
    "true": "ai",
}

_COMMON_COLUMNS: dict[str, tuple[str, ...]] = {
    "text": ("text", "content", "body", "document", "generation", "output"),
    "text_path": ("text_path", "file", "path", "filename"),
    "label": ("label", "is_ai", "ai_generated", "machine", "class", "target"),
    "id": ("id", "sample_id", "doc_id", "uid"),
    "document_id": ("document_id", "source_id", "paper_id", "parent_id"),
    "author_id": ("author_id", "author"),
    "domain": ("domain", "field", "discipline", "subject"),
    "section": ("section", "part", "section_name"),
    "model": ("model", "generator", "model_name"),
    "attack": ("attack", "perturbation", "transformation"),
    "decoding": ("decoding", "decoding_strategy"),
    "license": ("license", "licence", "rights"),
    "language": ("language", "lang"),
    "split": ("split", "partition", "fold"),
}


@dataclass(frozen=True)
class BenchmarkPreset:
    name: str
    source: str
    columns: dict[str, tuple[str, ...]]
    default_domain: str = "general"
    default_section: str = "body"
    default_label: str | None = None


PRESETS: dict[str, BenchmarkPreset] = {
    "generic": BenchmarkPreset(
        name="generic",
        source="benchmark",
        columns=_COMMON_COLUMNS,
    ),
    "raid": BenchmarkPreset(
        name="raid",
        source="raid",
        columns={
            **_COMMON_COLUMNS,
            "text": ("generation", "text", "output", "content"),
            "label": ("label", "target"),
            "document_id": ("source_id", "adv_source_id", "id"),
            "domain": ("domain", "scenario"),
            "model": ("model", "generator"),
            "decoding": ("decoding", "decoding_strategy"),
        },
        default_label="ai",
    ),
    "mgt_academic": BenchmarkPreset(
        name="mgt_academic",
        source="mgt_academic",
        columns={
            **_COMMON_COLUMNS,
            "text": ("text", "content", "abstract", "document"),
            "label": ("label", "is_ai", "target", "class"),
            "document_id": ("doc_id", "document_id", "paper_id", "id", "hash"),
            "domain": ("domain", "category", "field", "discipline"),
            "model": ("model", "generator", "llm"),
        },
    ),
    "medaid_ml": BenchmarkPreset(
        name="medaid_ml",
        source="medaid_ml",
        columns={
            **_COMMON_COLUMNS,
            "text": ("text", "abstract", "content", "body"),
            "label": ("target", "label", "is_ai", "ai_generated"),
            "model": ("source", "model", "generator"),
            "document_id": ("hash", "doc_id", "document_id", "id"),
        },
        default_domain="medicine",
    ),
    "miccai_biomedical": BenchmarkPreset(
        name="miccai_biomedical",
        source="miccai_biomedical",
        columns={
            **_COMMON_COLUMNS,
            "text": ("text", "abstract", "content"),
            "label": ("label", "is_ai", "ai_generated"),
        },
        default_domain="medicine",
    ),
}


def _normalize_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _clean_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return default
    return text


def _resolve_column(
    frame: pd.DataFrame,
    field: str,
    preset: BenchmarkPreset,
    overrides: Mapping[str, str] | None,
) -> str | None:
    if overrides and field in overrides:
        requested = str(overrides[field])
        if requested not in frame.columns:
            raise DataValidationError(
                f"--column-map field {field!r} points to missing column {requested!r}."
            )
        return requested
    lookup = {_normalize_name(column): column for column in frame.columns}
    for candidate in preset.columns.get(field, ()):
        found = lookup.get(_normalize_name(candidate))
        if found is not None:
            return found
    return None


def normalize_label(value: Any, label_map: Mapping[str, str] | None = None) -> str:
    """Normalize common human/AI label spellings."""

    if isinstance(value, (bool, np.bool_)):
        return "ai" if bool(value) else "human"
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return "ai" if int(value) == 1 else "human"
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return "ai" if float(value) == 1.0 else "human"
    key = _normalize_name(value)
    if label_map:
        for source, target in label_map.items():
            if _normalize_name(source) == key:
                target_key = _normalize_name(target)
                if target_key in {"human", "ai"}:
                    return target_key
                raise DataValidationError(
                    f"--label-map target must be 'human' or 'ai', got {target!r}."
                )
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    raise DataValidationError(
        f"Unrecognised label {value!r}; use --label-map to map dataset values."
    )


def _sanitize_id(value: Any, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    return text[:80] or fallback


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(path, lines=True, dtype=False)
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            frame = pd.DataFrame(raw)
        elif isinstance(raw, dict):
            if isinstance(raw.get("data"), list):
                frame = pd.DataFrame(raw["data"])
            else:
                try:
                    frame = pd.DataFrame.from_dict(raw, orient="index")
                except ValueError:
                    frame = pd.DataFrame([raw])
        else:
            raise DataValidationError("JSON benchmark input must be a list or object.")
    elif suffix in {".parquet", ".pq"}:
        try:
            frame = pd.read_parquet(path)
        except ImportError as exc:
            raise DataValidationError(
                "Reading Parquet requires pyarrow: pip install pyarrow."
            ) from exc
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError(f"Benchmark input is empty: {path}")
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()
        if "id" not in frame.columns and "index" in frame.columns:
            frame = frame.rename(columns={"index": "id"})
    return frame


def _assign_splits(
    frame: pd.DataFrame,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> pd.Series:
    groups = frame["document_id"].fillna(frame["doc_id"]).astype(str)
    unique = sorted(groups.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    if n >= 5:
        n_train = max(2, int(round(n * ratios[0])))
        n_val = max(1, int(round(n * ratios[1])))
        if n_train + n_val >= n:
            n_train = max(1, n - n_val - 1)
    elif n == 4:
        n_train, n_val = 2, 1
    elif n == 3:
        n_train, n_val = 1, 1
    elif n == 2:
        n_train, n_val = 1, 0
    else:
        n_train, n_val = 1, 0
    train_groups = set(unique[:n_train])
    validation_groups = set(unique[n_train : n_train + n_val])
    return pd.Series(
        [
            "train" if group in train_groups
            else "validation" if group in validation_groups
            else "test"
            for group in groups
        ],
        index=frame.index,
    )


def prepare_benchmark(
    input_path: str | Path,
    output_dir: str | Path,
    preset_name: str = "generic",
    column_map: Mapping[str, str] | None = None,
    label_map: Mapping[str, str] | None = None,
    default_label: str | None = None,
    min_words: int = 20,
    sample_size: int = 0,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert a dataset CSV/JSONL/Parquet into a canonical manifest."""

    if preset_name not in PRESETS:
        raise DataValidationError(
            f"Unknown benchmark preset {preset_name!r}. Choose from {sorted(PRESETS)}."
        )
    preset = PRESETS[preset_name]
    input_path = Path(input_path)
    if not input_path.exists():
        raise DataValidationError(f"Benchmark input not found: {input_path}")
    if input_path.is_dir():
        suffixes = {".csv", ".jsonl", ".ndjson", ".json", ".parquet", ".pq"}
        files = sorted(
            path for path in input_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in suffixes
            and path.name != "benchmark_manifest.csv"
        )
        if not files:
            raise DataValidationError(f"No benchmark files found under {input_path}")
        source = pd.concat([_read_table(path) for path in files], ignore_index=True)
        input_files = [str(path) for path in files]
    else:
        source = _read_table(input_path)
        input_files = [str(input_path)]
    input_rows = len(source)
    if sample_size and sample_size < len(source):
        source = source.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    output_path = Path(output_dir)
    text_dir = output_path / "texts"
    text_dir.mkdir(parents=True, exist_ok=True)

    text_col = _resolve_column(source, "text", preset, column_map)
    text_path_col = _resolve_column(source, "text_path", preset, column_map)
    label_col = _resolve_column(source, "label", preset, column_map)
    id_col = _resolve_column(source, "id", preset, column_map)
    document_col = _resolve_column(source, "document_id", preset, column_map)
    author_col = _resolve_column(source, "author_id", preset, column_map)
    domain_col = _resolve_column(source, "domain", preset, column_map)
    section_col = _resolve_column(source, "section", preset, column_map)
    model_col = _resolve_column(source, "model", preset, column_map)
    attack_col = _resolve_column(source, "attack", preset, column_map)
    decoding_col = _resolve_column(source, "decoding", preset, column_map)
    license_col = _resolve_column(source, "license", preset, column_map)
    language_col = _resolve_column(source, "language", preset, column_map)
    split_col = _resolve_column(source, "split", preset, column_map)
    if text_col is None and text_path_col is None:
        raise DataValidationError(
            "No text column found. Use --column-map to map the text field."
        )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, row in source.iterrows():
        sample_id = _sanitize_id(
            row[id_col] if id_col else f"row_{index + 1:06d}",
            fallback=f"row_{index + 1:06d}",
        )
        if sample_id in used_ids:
            sample_id = f"{sample_id}_{index + 1}"
        used_ids.add(sample_id)

        try:
            inline_text = _clean_str(row[text_col]) if text_col is not None else ""
            if inline_text:
                text = inline_text
            elif text_path_col is not None and _clean_str(row[text_path_col]):
                candidate = Path(_clean_str(row[text_path_col]))
                if not candidate.is_absolute():
                    candidate = input_path.parent / candidate
                text = candidate.read_text(encoding="utf-8-sig")
            else:
                raise DataValidationError("empty text")
            cleaned = clean_section_text(text)
            word_count = count_words(cleaned)
            if word_count < min_words:
                skipped.append(
                    {"sample_id": sample_id, "reason": f"below min_words={min_words}"}
                )
                continue
        except Exception as exc:
            skipped.append({"sample_id": sample_id, "reason": str(exc)})
            continue

        raw_label = _clean_str(row[label_col]) if label_col else ""
        if not raw_label and model_col:
            # Some generation benchmarks encode the label in the model name.
            model_name = _normalize_name(row[model_col])
            if model_name in {"human", "human_reference", "real", "original"}:
                raw_label = "human"
            elif model_name and model_name not in {"unknown", "none"}:
                raw_label = "ai"
        if not raw_label:
            raw_label = default_label or preset.default_label
        if not raw_label:
            skipped.append({"sample_id": sample_id, "reason": "missing label"})
            continue
        try:
            label = normalize_label(raw_label, label_map)
        except DataValidationError as exc:
            skipped.append({"sample_id": sample_id, "reason": str(exc)})
            continue

        text_file = text_dir / f"{sample_id}.txt"
        text_file.write_text(cleaned + "\n", encoding="utf-8")
        document_id = _sanitize_id(
            row[document_col] if document_col else sample_id,
            fallback=sample_id,
        )
        rows.append(
            {
                "doc_id": sample_id,
                "text_path": str(text_file.relative_to(output_path)).replace("\\", "/"),
                "author_id": (
                    _clean_str(row[author_col]) if author_col else ""
                )
                or ("human_unknown" if label == "human" else "ai_unknown"),
                "source": preset.source,
                "domain": _clean_str(row[domain_col], preset.default_domain)
                if domain_col
                else preset.default_domain,
                "section": _clean_str(row[section_col], preset.default_section)
                if section_col
                else preset.default_section,
                "license": _clean_str(row[license_col], "unknown")
                if license_col
                else "unknown",
                "document_id": document_id,
                "version": "v1",
                "date": "",
                "language": _clean_str(row[language_col], "en")
                if language_col
                else "en",
                "section_raw": "",
                "word_count": word_count,
                "split": _clean_str(row[split_col]).lower()
                if split_col
                else "",
                "notes": "",
                "label": label,
                "label_binary": 0 if label == "human" else 1,
                "benchmark": preset.name,
                "model": (_clean_str(row[model_col]) if model_col else "")
                or ("human" if label == "human" else "unknown"),
                "attack": _clean_str(row[attack_col], "none")
                if attack_col
                else "none",
                "decoding": _clean_str(row[decoding_col], "unknown")
                if decoding_col
                else "unknown",
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise DataValidationError(
            "No usable benchmark rows. Check text, label, and --min-words."
        )
    split_map = {"val": "validation", "valid": "validation"}
    frame["split"] = frame["split"].map(lambda value: split_map.get(value, value))
    if not frame["split"].isin(["train", "validation", "test"]).all():
        frame["split"] = _assign_splits(frame, seed=seed)

    columns = [
        "doc_id", "text_path", "author_id", "source", "domain", "section",
        "license", "document_id", "version", "date", "language", "section_raw",
        "word_count", "split", "notes", "label", "label_binary", "benchmark",
        "model", "attack", "decoding",
    ]
    manifest = frame[columns]
    manifest_path = output_path / "benchmark_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    label_counts = manifest["label"].value_counts().to_dict()
    warnings: list[str] = []
    if len(label_counts) < 2:
        warnings.append(
            "Only one label is present; classification experiments need both "
            "human and AI samples."
        )
    if len(manifest) < 30:
        warnings.append("Fewer than 30 samples; benchmark estimates are unstable.")
    for split_name in ("train", "validation", "test"):
        if int((manifest["split"] == split_name).sum()) == 0:
            warnings.append(f"Split {split_name!r} is empty after group assignment.")
    metadata: dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "preset": preset.name,
        "input": str(input_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "columns": {
            "text": text_col,
            "text_path": text_path_col,
            "label": label_col,
            "id": id_col,
            "document_id": document_col,
            "domain": domain_col,
            "section": section_col,
            "model": model_col,
            "attack": attack_col,
            "language": language_col,
        },
        "counts": {
            "n_input_files": int(len(input_files)),
            "n_input_rows": int(input_rows),
            "n_sampled_rows": int(len(source)),
            "n_samples": int(len(manifest)),
            "n_documents": int(manifest["document_id"].nunique()),
            "labels": {str(key): int(value) for key, value in label_counts.items()},
            "domains": int(manifest["domain"].nunique()),
            "sections": int(manifest["section"].nunique()),
            "languages": int(manifest["language"].nunique()),
            **{
                f"split_{split}": int((manifest["split"] == split).sum())
                for split in ("train", "validation", "test")
            },
        },
        "skipped": skipped,
        "warnings": warnings,
        "license": "See the source dataset; this manifest does not grant rights.",
    }
    (output_path / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest, metadata


# ---------------------------------------------------------------------------
# Synthetic fixture (for tests and pipeline smoke checks only)
# ---------------------------------------------------------------------------

_HUMAN_SUBJECTS = [
    "we recruited participants from two outpatient clinics",
    "we reviewed consecutive surgical records from a single centre",
    "we assembled a cohort of adults with newly diagnosed disease",
    "we collected samples from consenting volunteers",
]
_HUMAN_DETAILS = [
    "Baseline characteristics were summarised with medians and interquartile ranges",
    "Two reviewers independently extracted the outcome data",
    "Disagreements were resolved by discussion, and a third reviewer adjudicated",
    "The protocol was approved by the institutional ethics committee",
    "We prespecified the primary outcome and reported all secondary outcomes",
]
_HUMAN_HEDGES = [
    "however, the findings should be interpreted cautiously",
    "this association may reflect residual confounding",
    "the sample was small, so the estimate is imprecise",
    "these results are exploratory and require external validation",
]
_AI_SUBJECTS = [
    "the proposed framework demonstrates robust performance across multiple settings",
    "the analysis leverages a comprehensive dataset to evaluate the hypothesis",
    "the methodology incorporates a systematic approach to data processing",
    "the results highlight the importance of rigorous experimental design",
]
_AI_DETAILS = [
    "Moreover, the integration of advanced techniques facilitates a nuanced understanding of the underlying mechanisms",
    "Furthermore, the findings underscore the critical role of contextual factors in shaping observed outcomes",
    "In addition, the proposed approach provides a scalable and reproducible solution for real-world applications",
    "Overall, these results contribute to a growing body of evidence supporting the broader adoption of the framework",
]
_AI_ATTACKS = ["none", "paraphrase"]


def _human_text(rng: np.random.Generator, domain: str) -> str:
    sentences: list[str] = []
    for _ in range(rng.integers(5, 8)):
        subject = str(rng.choice(_HUMAN_SUBJECTS))
        detail = str(rng.choice(_HUMAN_DETAILS))
        if rng.random() < 0.35:
            detail = detail + "; " + str(rng.choice(_HUMAN_HEDGES))
        if domain == "medicine":
            detail += " (reported in accordance with STROBE guidance)"
        sentences.append(subject.capitalize() + "; " + detail + ".")
    if rng.random() < 0.20:
        sentences.append(str(rng.choice(_AI_DETAILS)) + ".")
    return " ".join(sentences)


def _ai_text(rng: np.random.Generator) -> str:
    sentences = []
    for _ in range(rng.integers(4, 6)):
        subject = str(rng.choice(_AI_SUBJECTS))
        detail = str(rng.choice(_AI_DETAILS))
        sentences.append(subject.capitalize() + "; " + detail + ".")
    if rng.random() < 0.20:
        sentences.append(
            "We note that " + str(rng.choice(_HUMAN_HEDGES)) + "."
        )
    if rng.random() < 0.35:
        sentences.append("We measured outcomes in the study cohort.")
    return " ".join(sentences)


def synth_benchmark(
    output_dir: str | Path,
    n_human: int = 40,
    n_ai: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a deterministic synthetic human/AI benchmark for smoke testing."""

    if n_human < 2 or n_ai < 2:
        raise DataValidationError("n_human and n_ai must each be at least 2.")
    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    text_dir = output_path / "texts"
    text_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    sections = ("introduction", "methods")
    domains = ("medicine", "computer_science")
    for index in range(n_human + n_ai):
        is_ai = index >= n_human
        doc_number = index + 1
        domain = domains[(doc_number - 1) % len(domains)]
        label = "ai" if is_ai else "human"
        document_id = f"synth_{'ai' if is_ai else 'human'}_{doc_number:03d}"
        model = str(rng.choice(["synth-ai-a", "synth-ai-b"])) if is_ai else "human"
        attack = str(rng.choice(_AI_ATTACKS)) if is_ai else "none"
        for section in sections:
            sample_id = f"{document_id}__{section}"
            text = _ai_text(rng) if is_ai else _human_text(rng, domain)
            text_file = text_dir / f"{sample_id}.txt"
            text_file.write_text(text + "\n", encoding="utf-8")
            rows.append(
                {
                    "doc_id": sample_id,
                    "text_path": str(text_file.relative_to(output_path)).replace("\\", "/"),
                    "author_id": "ai_generator" if is_ai else f"human_{doc_number:03d}",
                    "source": "synthetic_benchmark",
                    "domain": domain,
                    "section": section,
                    "license": "synthetic",
                    "document_id": document_id,
                    "version": "v1",
                    "date": "",
                    "language": "en",
                    "section_raw": "",
                    "word_count": count_words(text),
                    "split": "",
                    "notes": "synthetic fixture; not empirical evidence",
                    "label": label,
                    "label_binary": 1 if is_ai else 0,
                    "benchmark": "synthetic",
                    "model": model,
                    "attack": attack,
                    "decoding": "greedy",
                }
            )
    frame = pd.DataFrame(rows)
    frame["split"] = _assign_splits(frame, seed=seed)
    columns = [
        "doc_id", "text_path", "author_id", "source", "domain", "section",
        "license", "document_id", "version", "date", "language", "section_raw",
        "word_count", "split", "notes", "label", "label_binary", "benchmark",
        "model", "attack", "decoding",
    ]
    manifest = frame[columns]
    manifest_path = output_path / "benchmark_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    metadata: dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "preset": "synthetic",
        "manifest": str(manifest_path.resolve()),
        "counts": {
            "n_samples": int(len(manifest)),
            "n_documents": int(manifest["document_id"].nunique()),
            "labels": {
                "human": int((manifest["label"] == "human").sum()),
                "ai": int((manifest["label"] == "ai").sum()),
            },
        },
        "warnings": [
            "Synthetic fixture only. Do not report these results as benchmark evidence."
        ],
    }
    (output_path / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest, metadata

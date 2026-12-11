"""Experiment orchestration for E1-E6 and report generation."""

from __future__ import annotations

import json
import math
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .compare import (
    build_feature_shortlist,
    data_quality,
    document_comparison,
    document_variance_analysis,
    length_quartile_table,
    length_sensitivity,
    redundancy_analysis,
    section_comparison,
)
from .data import (
    DataValidationError,
    available_feature_columns,
    load_features,
    load_manifest,
    read_text_file,
    resolve_text_path,
    sha256_file,
)
from .definitions import FEATURE_NAMES, feature_table
from .features import extract_features, load_nlp, values_equal
from .profile import lodo_stability
from .report import write_report

DEFAULT_SEED = 42


def _version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def check_reproducibility(
    manifest: pd.DataFrame,
    manifest_path: str | Path,
    nlp,
    sample_size: int = 50,
    seed: int = DEFAULT_SEED,
    tolerance: float = 0.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Experiment E1: extract sampled texts twice and compare every feature."""

    if manifest.empty:
        return {"status": "skipped", "reason": "empty manifest"}, pd.DataFrame()

    if sample_size > 0 and len(manifest) > sample_size:
        rng = np.random.default_rng(seed)
        indices = np.sort(
            rng.choice(len(manifest), size=sample_size, replace=False)
        )
        sample = manifest.iloc[indices]
    else:
        sample = manifest

    mismatches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    compared_values = 0
    max_abs_diff = 0.0

    for _, row in sample.iterrows():
        try:
            text = read_text_file(resolve_text_path(manifest_path, row["text_path"]))
            first = extract_features(text, nlp)
            second = extract_features(text, nlp)
        except Exception as exc:  # keep the experiment running per document
            errors.append({"doc_id": str(row["doc_id"]), "error": str(exc)})
            continue

        for feature in FEATURE_NAMES:
            left = first.get(feature, math.nan)
            right = second.get(feature, math.nan)
            compared_values += 1
            if values_equal(left, right, tolerance=tolerance):
                continue
            difference = (
                abs(float(left) - float(right))
                if np.isfinite(left) and np.isfinite(right)
                else math.nan
            )
            if np.isfinite(difference):
                max_abs_diff = max(max_abs_diff, float(difference))
            mismatches.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "feature": feature,
                    "first_run": left,
                    "second_run": right,
                    "abs_diff": difference,
                }
            )

    comparison = {
        "status": "ok",
        "n_documents_compared": int(len(sample) - len(errors)),
        "n_features_per_document": len(FEATURE_NAMES),
        "n_values_compared": int(compared_values),
        "n_mismatches": int(len(mismatches)),
        "exact_match": bool(not mismatches and not errors),
        "max_abs_diff": float(max_abs_diff),
        "tolerance": float(tolerance),
        "errors": errors,
    }
    return comparison, pd.DataFrame(mismatches)


def _write_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> str | None:
    if frame is None or frame.empty:
        return None
    frame.to_csv(path, index=index)
    return path.name


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_experiments(
    features_path: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
    min_section_n: int = 3,
    min_document_n: int = 2,
    redundancy_threshold: float = 0.9,
    redundancy_min_n: int = 10,
    e1_sample: int = 50,
    skip_e1: bool = False,
    spacy_model: str = "en_core_web_sm",
    make_plots: bool = True,
    max_missing: float = 0.20,
    max_length_rho: float = 0.50,
) -> dict[str, Any]:
    """Run all designed experiments and write a reproducibility bundle."""

    features_path = Path(features_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    features = load_features(features_path)
    feature_columns = available_feature_columns(features)
    if not feature_columns:
        raise DataValidationError("No registry feature columns found.")

    warnings: list[str] = []
    outputs: dict[str, str | None] = {}
    quality_summary, quality_features = data_quality(features, feature_columns)

    # ------------------------------------------------------------- experiment 1
    e1_comparison: dict[str, Any] = {
        "status": "skipped",
        "reason": "manifest not supplied or --skip-e1",
    }
    e1_mismatches = pd.DataFrame()
    if manifest_path and not skip_e1:
        manifest = load_manifest(manifest_path)
        nlp = load_nlp(spacy_model)
        e1_comparison, e1_mismatches = check_reproducibility(
            manifest, manifest_path, nlp, sample_size=e1_sample, seed=seed
        )
    elif not manifest_path:
        warnings.append(
            "E1 skipped: pass --manifest to compare raw-text extraction twice."
        )

    # ------------------------------------------------------------- experiment 2
    if "doc_id" in features.columns:
        e2_descriptives, e2_tests = document_comparison(
            features, min_n=min_document_n, n_boot=n_boot, seed=seed
        )
        e2_variance = document_variance_analysis(
            features,
            min_sections=min_document_n,
            n_boot=n_boot,
            seed=seed,
        )
    else:
        e2_descriptives, e2_tests = pd.DataFrame(), pd.DataFrame()
        e2_variance = pd.DataFrame()
        warnings.append("E2 skipped: feature table has no doc_id column.")

    # ------------------------------------------------------------- experiment 3
    if "section" in features.columns:
        e3_descriptives, e3_tests = section_comparison(
            features, min_n=min_section_n, n_boot=n_boot, seed=seed
        )
    else:
        e3_descriptives, e3_tests = pd.DataFrame(), pd.DataFrame()
        warnings.append("E3 skipped: feature table has no section column.")

    # ------------------------------------------------------------- experiment 4
    e4_length = length_sensitivity(features, n_boot=n_boot, seed=seed)
    e4_quartiles = length_quartile_table(features)

    # ------------------------------------------------------------- experiment 5
    e5_correlations, e5_pairs, e5_clusters = redundancy_analysis(
        features,
        threshold=redundancy_threshold,
        min_n=max(3, redundancy_min_n),
    )

    # ------------------------------------------------------------- experiment 6
    e6_stability_frames: list[pd.DataFrame] = []
    e6_z_frames: list[pd.DataFrame] = []
    if "author_id" in features.columns:
        for author_id, author_frame in features.groupby("author_id", sort=True):
            if len(author_frame) < 3:
                continue
            try:
                stability, z_consistency = lodo_stability(
                    features, str(author_id), group_by=None, min_values=3
                )
            except ValueError:
                continue
            if not stability.empty:
                stability.insert(0, "author_id", str(author_id))
                e6_stability_frames.append(stability)
            if not z_consistency.empty:
                z_consistency.insert(0, "author_id", str(author_id))
                e6_z_frames.append(z_consistency)
    e6_stability = (
        pd.concat(e6_stability_frames, ignore_index=True)
        if e6_stability_frames
        else pd.DataFrame()
    )
    e6_z = (
        pd.concat(e6_z_frames, ignore_index=True)
        if e6_z_frames
        else pd.DataFrame()
    )
    if e6_stability.empty:
        warnings.append(
            "E6 skipped: no author had at least 2 documents and 3 finite "
            "values per feature."
        )

    # ------------------------------------------------------------- shortlist
    shortlist, excluded = build_feature_shortlist(
        quality_features,
        e4_length,
        e5_clusters,
        max_missing=max_missing,
        max_abs_rho=max_length_rho,
    )

    # ------------------------------------------------------------- write files
    outputs["feature_dictionary"] = _write_csv(
        pd.DataFrame(feature_table()), output_path / "feature_dictionary.csv"
    )
    outputs["data_quality_features"] = _write_csv(
        quality_features, output_path / "data_quality_features.csv"
    )
    outputs["e1_mismatches"] = _write_csv(
        e1_mismatches, output_path / "e1_mismatches.csv"
    )
    outputs["e2_document_descriptives"] = _write_csv(
        e2_descriptives, output_path / "e2_document_descriptives.csv"
    )
    outputs["e2_document_tests"] = _write_csv(
        e2_tests, output_path / "e2_document_tests.csv"
    )
    outputs["e2_document_variance"] = _write_csv(
        e2_variance, output_path / "e2_document_variance.csv"
    )
    outputs["e3_section_descriptives"] = _write_csv(
        e3_descriptives, output_path / "e3_section_descriptives.csv"
    )
    outputs["e3_section_tests"] = _write_csv(
        e3_tests, output_path / "e3_section_tests.csv"
    )
    outputs["e4_length_sensitivity"] = _write_csv(
        e4_length, output_path / "e4_length_sensitivity.csv"
    )
    outputs["e4_length_quartiles"] = _write_csv(
        e4_quartiles, output_path / "e4_length_quartiles.csv"
    )
    outputs["e5_feature_correlations"] = _write_csv(
        e5_correlations, output_path / "e5_feature_correlations.csv", index=True
    )
    outputs["e5_redundant_pairs"] = _write_csv(
        e5_pairs, output_path / "e5_redundant_pairs.csv"
    )
    outputs["e5_redundancy_clusters"] = _write_csv(
        e5_clusters, output_path / "e5_redundancy_clusters.csv"
    )
    outputs["e6_lodo_stability"] = _write_csv(
        e6_stability, output_path / "e6_lodo_stability.csv"
    )
    outputs["e6_lodo_z_consistency"] = _write_csv(
        e6_z, output_path / "e6_lodo_z_consistency.csv"
    )
    outputs["feature_shortlist"] = _write_csv(
        shortlist, output_path / "feature_shortlist.csv"
    )
    outputs["excluded_features"] = _write_csv(
        excluded, output_path / "excluded_features.csv"
    )

    # ------------------------------------------------------------- warnings
    if quality_summary.get("parser_features_missing"):
        warnings.append(
            "spaCy POS/dependency features are entirely missing. Install "
            "en_core_web_sm for the full syntax feature set."
        )
    if (
        "doc_id" in features.columns
        and quality_summary.get("n_authors", 0)
        and quality_summary.get("n_documents", 0)
    ):
        per_author = features.groupby("author_id")["doc_id"].nunique()
        small_authors = int((per_author < 10).sum())
        if small_authors:
            warnings.append(
                f"{small_authors} author(s) have fewer than 10 independent "
                "documents; report their profiles descriptively."
            )
    if "source" in features.columns and features["source"].nunique() > 1:
        warnings.append(
            "Multiple sources are present. Do not pool personal baseline and "
            "external reference corpora into one author profile."
        )
    if not e3_tests.empty:
        warnings.append(
            "E3 uses section-level samples. Sections from the same document "
            "are not independent; treat q-values as exploratory."
        )
    if not e4_length.empty:
        high = int((e4_length["length_sensitivity"] == "high").sum())
        if high:
            warnings.append(
                f"{high} feature(s) show high length sensitivity (|rho| >= 0.5); "
                "see E4 before comparing documents of different lengths."
            )

    metadata: dict[str, Any] = {
        "schema": "academic-stats-experiments/v0.5",
        "package_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "scipy": _version("scipy"),
            "spacy": _version("spacy"),
        },
        "inputs": {
            "features": str(features_path.resolve()),
            "features_sha256": sha256_file(features_path),
            "manifest": str(Path(manifest_path).resolve())
            if manifest_path
            else None,
            "manifest_sha256": sha256_file(manifest_path)
            if manifest_path
            else None,
        },
        "parameters": {
            "seed": int(seed),
            "bootstrap_resamples": int(n_boot),
            "min_section_n": int(min_section_n),
            "min_document_n": int(min_document_n),
            "redundancy_threshold": float(redundancy_threshold),
            "redundancy_min_n": int(redundancy_min_n),
            "e1_sample": int(e1_sample),
            "skip_e1": bool(skip_e1),
            "spacy_model": spacy_model,
            "max_missing": float(max_missing),
            "max_length_rho": float(max_length_rho),
        },
        "data_quality": quality_summary,
        "e1_reproducibility": e1_comparison,
        "counts": {
            "n_rows": int(len(features)),
            "n_features": len(feature_columns),
            "e2_tests": int(len(e2_tests)),
            "e2_variance_features": int(len(e2_variance)),
            "e3_tests": int(len(e3_tests)),
            "e4_tested_features": int(len(e4_length)),
            "e5_redundant_pairs": int(len(e5_pairs)),
            "e6_feature_author_rows": int(len(e6_stability)),
            "shortlist_features": int(len(shortlist)),
        },
        "outputs": {key: value for key, value in outputs.items() if value},
        "warnings": warnings,
    }
    plot_paths: dict[str, str] = {}
    if make_plots:
        try:
            from .plots import plot_correlation_heatmap, plot_length_sensitivity

            plot_dir = output_path / "plots"
            plot_dir.mkdir(exist_ok=True)
            length_plot = plot_length_sensitivity(
                e4_length, plot_dir / "e4_length_sensitivity.png"
            )
            if length_plot:
                plot_paths["length_sensitivity"] = str(length_plot.name)
            heatmap = plot_correlation_heatmap(
                e5_correlations, plot_dir / "e5_correlation_heatmap.png"
            )
            if heatmap:
                plot_paths["correlation_heatmap"] = str(heatmap.name)
        except Exception as exc:  # plotting is optional
            warnings.append(f"Plots skipped: {exc}")
    metadata["plots"] = plot_paths
    outputs["report"] = "report.md"
    metadata["outputs"] = {key: value for key, value in outputs.items() if value}

    write_report(
        output_path / "report.md",
        metadata=metadata,
        quality=quality_summary,
        quality_features=quality_features,
        e2_tests=e2_tests,
        e2_variance=e2_variance,
        e3_tests=e3_tests,
        e4_length=e4_length,
        e5_pairs=e5_pairs,
        e5_clusters=e5_clusters,
        e6_stability=e6_stability,
        shortlist=shortlist,
        excluded=excluded,
    )
    (output_path / "experiment_metadata.json").write_text(
        json.dumps(_json_safe(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata

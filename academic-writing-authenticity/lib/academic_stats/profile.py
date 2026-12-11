"""Author-level descriptive profiles, section stratification, and stability.

A profile is a robust summary of an author's observed writing samples.  It is
not a classifier, and a robust z-score is not an AI-origin probability.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .data import available_feature_columns, document_key_series
from .definitions import FEATURE_BY_NAME
from .stats import (
    DEFAULT_SEED,
    normalized_change,
    robust_scale,
    robust_summary,
    robust_z,
    spearman_analysis,
)

ALL_SCOPE = "__all__"
DEFAULT_MIN_GROUP_N = 3
STABILITY_THRESHOLD = 0.25


def _author_rows(df: pd.DataFrame, author_id: str) -> pd.DataFrame:
    if "author_id" not in df.columns:
        raise ValueError("Feature table has no author_id column.")
    mask = df["author_id"].fillna("").astype(str).str.strip() == str(author_id).strip()
    author = df.loc[mask].copy()
    if author.empty:
        known = sorted(
            {str(value) for value in df["author_id"].dropna().unique()}
        )
        raise ValueError(
            f"No rows for author_id={author_id!r}. Known authors: {known}"
        )
    return author


def _group_values(frame: pd.DataFrame, group_by: str | None) -> list[tuple[str, pd.DataFrame]]:
    scopes: list[tuple[str, pd.DataFrame]] = [(ALL_SCOPE, frame)]
    if group_by:
        if group_by not in frame.columns:
            raise ValueError(f"Feature table has no {group_by!r} column.")
        labels = frame[group_by].fillna("unknown").astype(str).str.strip()
        labels = labels.where(labels.ne(""), "unknown")
        for value, subset in frame.groupby(labels, sort=True):
            scopes.append((str(value), subset))
    return scopes


def build_profile(
    df: pd.DataFrame,
    author_id: str,
    group_by: str | None = None,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a robust profile for one author.

    Returns ``(summary_frame, metadata)``.  When ``group_by`` is set, the
    summary contains an ``__all__`` row block plus one block per group, so
    deviations can fall back to the pooled profile for small groups.
    """

    author = _author_rows(df, author_id)
    feature_columns = available_feature_columns(author)
    if not feature_columns:
        raise ValueError("No registry feature columns found in the feature table.")

    rows: list[dict[str, Any]] = []
    for scope, subset in _group_values(author, group_by):
        document_keys = document_key_series(subset)
        for feature in feature_columns:
            summary = robust_summary(
                subset[feature], n_boot=n_boot, seed=seed
            )
            definition = FEATURE_BY_NAME[feature]
            rows.append(
                {
                    "scope": scope,
                    "feature": feature,
                    "feature_group": definition.group,
                    "n_samples": int(len(subset)),
                    "n_documents": int(document_keys.nunique()),
                    **summary,
                }
            )
    summary_frame = pd.DataFrame(rows)

    total_words = (
        float(pd.to_numeric(author["word_count"], errors="coerce").sum())
        if "word_count" in author.columns
        else math.nan
    )
    metadata: dict[str, Any] = {
        "author_id": str(author_id),
        "n_samples": int(len(author)),
        "n_documents": int(document_key_series(author).nunique()),
        "n_features": len(feature_columns),
        "total_words": total_words,
        "group_by": group_by or "none",
        "min_group_n": int(min_group_n),
        "bootstrap_resamples": int(n_boot),
        "seed": int(seed),
        "scopes": {
            str(scope): int(len(subset))
            for scope, subset in _group_values(author, group_by)
        },
        "interpretation": (
            "Descriptive statistics only. Robust deviations are exploratory and "
            "must not be read as authorship or AI-origin evidence."
        ),
    }
    warnings: list[str] = []
    if metadata["n_documents"] < 10:
        warnings.append(
            "Fewer than 10 independent documents: report the profile "
            "descriptively and treat confidence intervals as wide."
        )
    if np.isfinite(total_words) and total_words < 10_000:
        warnings.append(
            "Fewer than 10,000 words in the profile: uncertainty is large."
        )
    if warnings:
        metadata["warning"] = " ".join(warnings)
    return summary_frame, metadata


def _summary_lookup(summary: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    return {
        (str(row["scope"]), str(row["feature"])): row
        for _, row in summary.iterrows()
    }


def compute_deviations(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    group_by: str | None = None,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    leave_one_document_out: bool = True,
) -> pd.DataFrame:
    """Attach robust z-scores to every sample.

    By default a sample is compared with a baseline that excludes its own
    document.  This prevents a document from helping define the baseline it is
    scored against.  When the remaining group has fewer than ``min_group_n``
    samples the pooled profile is used; if even that is too small, the full
    profile is used and the row is marked as self-inclusive.
    """

    out = df.copy()
    lookup = _summary_lookup(summary)
    feature_columns = [
        feature for feature in available_feature_columns(out)
        if (ALL_SCOPE, feature) in lookup
    ]
    scope_frames = {
        str(scope): subset for scope, subset in _group_values(out, group_by)
    }
    documents = document_key_series(out).astype(str)
    for feature in feature_columns:
        out[f"{feature}__robust_z"] = np.nan

    def count_excluding(scope: str, document: str) -> int:
        subset = scope_frames[scope]
        subset_documents = documents.loc[subset.index].astype(str)
        return int((subset_documents != document).sum())

    cache: dict[tuple[str, str, str], tuple[float, float, int] | None] = {}

    def leave_one_out_params(
        scope: str, document: str, feature: str
    ) -> tuple[float, float, int] | None:
        key = (scope, document, feature)
        if key in cache:
            return cache[key]
        subset = scope_frames[scope]
        subset_documents = documents.loc[subset.index].astype(str)
        values = pd.to_numeric(
            subset.loc[subset_documents != document, feature], errors="coerce"
        ).to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < min_group_n:
            cache[key] = None
            return None
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = robust_scale(median, mad, float(q75 - q25))
        result = (median, scale, len(values))
        cache[key] = result
        return result

    scopes: list[str] = []
    modes: list[str] = []
    self_inclusive_counts: list[int] = []
    baseline_min: list[float] = []
    baseline_max: list[float] = []
    evaluated: list[int] = []
    max_abs: list[float] = []
    top_features: list[str] = []

    for row_index, row in out.iterrows():
        document = documents.loc[row_index]
        candidates: list[str] = []
        if group_by and group_by in out.columns:
            label = str(row.get(group_by, "unknown")).strip() or "unknown"
            candidates.append(label)
        candidates.append(ALL_SCOPE)

        chosen_scope = ALL_SCOPE
        for candidate in candidates:
            if candidate not in scope_frames:
                continue
            available = (
                count_excluding(candidate, document)
                if leave_one_document_out
                else len(scope_frames[candidate])
            )
            if available >= min_group_n:
                chosen_scope = candidate
                break
        scopes.append(chosen_scope)
        modes.append(
            "leave-one-document-out" if leave_one_document_out else "full-profile"
        )

        absolute_values: list[tuple[float, str]] = []
        z_count = 0
        self_inclusive = 0
        baseline_sizes: list[int] = []
        for feature in feature_columns:
            median = math.nan
            scale = math.nan
            baseline_n = 0
            used_full_profile = not leave_one_document_out
            if leave_one_document_out:
                params = leave_one_out_params(chosen_scope, document, feature)
                if params is None and chosen_scope != ALL_SCOPE:
                    params = leave_one_out_params(ALL_SCOPE, document, feature)
                if params is not None:
                    median, scale, baseline_n = params
            if not np.isfinite(median) or not np.isfinite(scale):
                stats_row = lookup.get((chosen_scope, feature))
                if stats_row is None:
                    stats_row = lookup[(ALL_SCOPE, feature)]
                median = float(stats_row["median"])
                scale = float(stats_row["scale"])
                baseline_n = int(stats_row["n_values"])
                used_full_profile = True
            z_value = robust_z(row[feature], median, scale)
            out.loc[row_index, f"{feature}__robust_z"] = z_value
            if baseline_n:
                baseline_sizes.append(int(baseline_n))
            if np.isfinite(z_value):
                z_count += 1
                absolute_values.append((abs(float(z_value)), feature))
                if used_full_profile:
                    self_inclusive += 1
        evaluated.append(z_count)
        self_inclusive_counts.append(self_inclusive)
        baseline_min.append(float(min(baseline_sizes)) if baseline_sizes else math.nan)
        baseline_max.append(float(max(baseline_sizes)) if baseline_sizes else math.nan)
        if absolute_values:
            absolute_values.sort(key=lambda item: item[0], reverse=True)
            max_abs.append(absolute_values[0][0])
            top_features.append(absolute_values[0][1])
        else:
            max_abs.append(math.nan)
            top_features.append("")

    out["profile_scope"] = scopes
    out["deviation_mode"] = modes
    out["self_inclusive_features"] = self_inclusive_counts
    out["baseline_n_min"] = baseline_min
    out["baseline_n_max"] = baseline_max
    out["n_features_evaluated"] = evaluated
    out["max_abs_robust_z"] = max_abs
    out["top_deviation_feature"] = top_features
    return out


def lodo_stability(
    df: pd.DataFrame,
    author_id: str,
    group_by: str | None = None,
    min_values: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-document-out profile stability (experiment E6).

    For every scope and feature:

    - recompute the median after removing each document once;
    - normalize the change by the full-profile robust scale;
    - compare full-profile vs leave-one-out robust z-scores for held-out
      documents, which exposes self-inclusion inflation.

    Documents, not sections, are the resampling unit.
    """

    author = _author_rows(df, author_id)
    feature_columns = available_feature_columns(author)
    stability_rows: list[dict[str, Any]] = []
    z_rows: list[dict[str, Any]] = []

    for scope, subset in _group_values(author, group_by):
        document_keys = document_key_series(subset)
        unique_documents = sorted(str(value) for value in document_keys.unique())
        for feature in feature_columns:
            values = pd.to_numeric(subset[feature], errors="coerce").to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if len(finite) < min_values or len(unique_documents) < 2:
                continue
            base = robust_summary(finite, n_boot=0)
            base_median = float(base["median"])
            base_scale = float(base["scale"])

            changes: list[float] = []
            raw_changes: list[float] = []
            for document in unique_documents:
                remaining = subset.loc[document_keys.astype(str) != document, feature]
                remaining_values = pd.to_numeric(
                    remaining, errors="coerce"
                ).to_numpy(dtype=float)
                remaining_values = remaining_values[np.isfinite(remaining_values)]
                if len(remaining_values) < min_values:
                    continue
                loo_median = float(np.median(remaining_values))
                raw_changes.append(abs(loo_median - base_median))
                changes.append(
                    normalized_change(loo_median, base_median, base_scale)
                )

            finite_changes = [c for c in changes if np.isfinite(c)]
            if not finite_changes:
                continue
            max_change = max(finite_changes)
            stability_rows.append(
                {
                    "scope": scope,
                    "feature": feature,
                    "feature_group": FEATURE_BY_NAME[feature].group,
                    "n_documents": len(unique_documents),
                    "n_values": len(finite),
                    "full_median": base_median,
                    "full_scale": base_scale,
                    "max_abs_change": max(raw_changes) if raw_changes else math.nan,
                    "max_normalized_change": max_change,
                    "mean_normalized_change": (
                        float(np.mean(finite_changes)) if finite_changes else math.nan
                    ),
                    "stable_0_25": bool(
                        np.isfinite(max_change) and max_change <= STABILITY_THRESHOLD
                    ),
                }
            )

            # z-score consistency for held-out documents
            z_full: list[float] = []
            z_loo: list[float] = []
            for document in unique_documents:
                document_rows = subset.loc[document_keys.astype(str) == document]
                doc_values = pd.to_numeric(
                    document_rows[feature], errors="coerce"
                ).to_numpy(dtype=float)
                doc_values = doc_values[np.isfinite(doc_values)]
                if not len(doc_values):
                    continue
                doc_median = float(np.median(doc_values))
                z_full_value = robust_z(doc_median, base_median, base_scale)

                remaining = subset.loc[document_keys.astype(str) != document, feature]
                remaining_values = pd.to_numeric(
                    remaining, errors="coerce"
                ).to_numpy(dtype=float)
                remaining_values = remaining_values[np.isfinite(remaining_values)]
                if len(remaining_values) < min_values:
                    continue
                loo_median = float(np.median(remaining_values))
                loo_mad = float(np.median(np.abs(remaining_values - loo_median)))
                loo_q25, _, loo_q75 = np.quantile(remaining_values, [0.25, 0.5, 0.75])
                loo_scale = robust_scale(loo_median, loo_mad, float(loo_q75 - loo_q25))
                if not np.isfinite(loo_scale) or loo_scale <= 0:
                    loo_scale = base_scale
                z_loo_value = robust_z(doc_median, loo_median, loo_scale)
                if np.isfinite(z_full_value) and np.isfinite(z_loo_value):
                    z_full.append(float(z_full_value))
                    z_loo.append(float(z_loo_value))

            if len(z_full) < 3:
                continue
            correlation = spearman_analysis(
                z_full, z_loo, n_boot=0
            )["spearman_rho"]
            mean_full = float(np.mean(np.abs(z_full))) if z_full else math.nan
            mean_loo = float(np.mean(np.abs(z_loo))) if z_loo else math.nan
            inflation = (
                mean_full / mean_loo
                if np.isfinite(mean_loo) and mean_loo > 0
                else math.nan
            )
            z_rows.append(
                {
                    "scope": scope,
                    "feature": feature,
                    "feature_group": FEATURE_BY_NAME[feature].group,
                    "n_pairs": len(z_full),
                    "z_spearman_full_vs_loo": correlation,
                    "mean_abs_z_full": mean_full,
                    "mean_abs_z_loo": mean_loo,
                    "self_inclusion_inflation": inflation,
                    "max_abs_z_full": (
                        float(np.max(np.abs(z_full))) if z_full else math.nan
                    ),
                }
            )

    return pd.DataFrame(stability_rows), pd.DataFrame(z_rows)

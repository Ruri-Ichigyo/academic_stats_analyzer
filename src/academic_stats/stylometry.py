"""Personal Stylometry Engine.

Phase 2 adds three things on top of the descriptive author profile:

1. a versioned, exportable **stylometric profile**;
2. **target-text comparison** with robust z-scores, approximate percentiles,
   and feature-level explanations;
3. **internal consistency** analysis using leave-one-document-out baselines and
   a pairwise document distance matrix.

Everything remains descriptive.  A profile distance is not an authorship
probability, an AI-origin score, or a claim about writing quality.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .corpus import normalize_section
from .data import (
    DataValidationError,
    available_feature_columns,
    document_key_series,
    load_manifest,
    read_text_file,
    resolve_text_path,
)
from .definitions import FEATURE_BY_NAME
from .features import extract_features
from .profile import ALL_SCOPE, DEFAULT_MIN_GROUP_N, build_profile
from .stats import robust_scale

PROFILE_SCHEMA = "academic-stats-stylometry-profile/v1"
PROFILE_QUANTILES: tuple[float, ...] = tuple(
    float(value) for value in np.linspace(0.0, 1.0, 21)
)
MIN_SCALE_N = 5


def _num(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _finite(values: Any) -> np.ndarray:
    array = np.asarray(list(values), dtype=float).ravel()
    return array[np.isfinite(array)]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _author_frame(df: pd.DataFrame, author_id: str) -> pd.DataFrame:
    if "author_id" not in df.columns:
        raise DataValidationError("Feature table has no author_id column.")
    mask = df["author_id"].fillna("").astype(str).str.strip() == str(author_id).strip()
    author = df.loc[mask].copy()
    if author.empty:
        raise DataValidationError(f"No rows for author_id={author_id!r}.")
    return author


def _scope_frames(author: pd.DataFrame, group_by: str | None):
    frames: dict[str, pd.DataFrame] = {ALL_SCOPE: author}
    if group_by and group_by in author.columns:
        labels = author[group_by].fillna("unknown").astype(str).str.strip()
        labels = labels.where(labels.ne(""), "unknown")
        for value, subset in author.groupby(labels, sort=True):
            frames[str(value)] = subset
    return frames


def build_stylometric_profile(
    features: pd.DataFrame,
    author_id: str,
    group_by: str | None = "section",
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a versioned, JSON-serialisable stylometric profile."""

    author = _author_frame(features, author_id)
    summary, metadata = build_profile(
        features,
        author_id,
        group_by=group_by,
        min_group_n=min_group_n,
        n_boot=n_boot,
        seed=seed,
    )
    feature_names = available_feature_columns(author)
    if not feature_names:
        raise DataValidationError("No registry features available for this author.")

    summary_lookup = {
        (str(row["scope"]), str(row["feature"])): row
        for _, row in summary.iterrows()
    }
    scopes: dict[str, Any] = {}
    for scope, subset in _scope_frames(author, group_by).items():
        baselines: dict[str, Any] = {}
        for feature in feature_names:
            row = summary_lookup.get((scope, feature))
            if row is None:
                continue
            values = _finite(
                pd.to_numeric(subset[feature], errors="coerce").dropna()
            )
            quantiles = (
                np.quantile(values, PROFILE_QUANTILES).tolist()
                if len(values)
                else [math.nan] * len(PROFILE_QUANTILES)
            )
            definition = FEATURE_BY_NAME[feature]
            baselines[feature] = {
                "feature": feature,
                "feature_group": definition.group,
                "definition": definition.definition,
                "formula": definition.formula,
                "unit": definition.unit,
                "notes": definition.notes,
                "n_values": int(row["n_values"]),
                "n_documents": int(row["n_documents"]),
                "median": _num(row["median"]),
                "mean": _num(row["mean"]),
                "sd": _num(row["sd"]),
                "q25": _num(row["q25"]),
                "q75": _num(row["q75"]),
                "iqr": _num(row["iqr"]),
                "mad": _num(row["mad"]),
                "scale": _num(row["scale"]),
                "ci_low": _num(row["ci_low"]),
                "ci_high": _num(row["ci_high"]),
                "quantiles": quantiles,
            }
        scopes[scope] = {
            "n_samples": int(len(subset)),
            "n_documents": int(document_key_series(subset).nunique()),
            "baselines": baselines,
        }

    profile: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "author_id": str(author_id),
        "group_by": group_by or "none",
        "min_group_n": int(min_group_n),
        "bootstrap_resamples": int(n_boot),
        "seed": int(seed),
        "feature_names": list(feature_names),
        "style_feature_names": [
            feature for feature in feature_names
            if not FEATURE_BY_NAME[feature].length_mechanical
        ],
        "quantile_probs": list(PROFILE_QUANTILES),
        "metadata": metadata,
        "scopes": scopes,
        "interpretation": (
            "Descriptive author baseline. Robust z-scores and percentiles are "
            "deviation measures, not authorship or AI-origin probabilities."
        ),
    }
    # Export the author's own leave-one-document-out reference distribution so
    # a reloaded profile can calibrate target checks without the feature table.
    try:
        reference_distances, _, _ = internal_consistency(
            features, profile, min_group_n=min_group_n
        )
        profile["reference_distances"] = (
            reference_distances["median_abs_z"].dropna().astype(float).tolist()
            if not reference_distances.empty
            else []
        )
        profile["reference_distance_n"] = int(len(profile["reference_distances"]))
    except (ValueError, KeyError, DataValidationError):
        profile["reference_distances"] = []
        profile["reference_distance_n"] = 0
    return profile


def save_stylometric_profile(profile: Mapping[str, Any], path: str | Path) -> Path:
    """Write a profile as strict JSON (no NaN tokens)."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(profile), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return output


def load_stylometric_profile(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a stylometric profile."""

    profile_path = Path(path)
    if not profile_path.exists():
        raise DataValidationError(f"Stylometry profile not found: {profile_path}")
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid profile JSON: {exc}") from exc
    if not isinstance(profile, dict):
        raise DataValidationError("Profile root must be a JSON object.")
    if profile.get("schema") != PROFILE_SCHEMA:
        raise DataValidationError(
            f"Unsupported profile schema: {profile.get('schema')!r}"
        )
    for key in ("author_id", "scopes", "feature_names"):
        if key not in profile:
            raise DataValidationError(f"Profile is missing {key!r}.")
    if ALL_SCOPE not in profile["scopes"]:
        raise DataValidationError("Profile has no pooled __all__ scope.")
    return profile


def profile_summary_frame(profile: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten profile baselines into a CSV-friendly table."""

    rows: list[dict[str, Any]] = []
    for scope, block in profile["scopes"].items():
        for feature, baseline in block["baselines"].items():
            rows.append(
                {
                    "scope": scope,
                    "feature": feature,
                    "feature_group": baseline.get("feature_group"),
                    "n_values": baseline.get("n_values"),
                    "n_documents": baseline.get("n_documents"),
                    "median": _num(baseline.get("median")),
                    "mean": _num(baseline.get("mean")),
                    "sd": _num(baseline.get("sd")),
                    "q25": _num(baseline.get("q25")),
                    "q75": _num(baseline.get("q75")),
                    "iqr": _num(baseline.get("iqr")),
                    "mad": _num(baseline.get("mad")),
                    "scale": _num(baseline.get("scale")),
                    "ci_low": _num(baseline.get("ci_low")),
                    "ci_high": _num(baseline.get("ci_high")),
                    "unit": baseline.get("unit"),
                    "length_mechanical": FEATURE_BY_NAME[feature].length_mechanical,
                    "definition": baseline.get("definition"),
                }
            )
    return pd.DataFrame(rows)


def _scope_candidates(profile: Mapping[str, Any], section: str | None) -> list[str]:
    candidates: list[str] = []
    if section:
        key = normalize_section(str(section))
        if key in profile["scopes"]:
            candidates.append(key)
        if section in profile["scopes"] and section not in candidates:
            candidates.append(section)
    candidates.append(ALL_SCOPE)
    return candidates


def choose_scope(
    profile: Mapping[str, Any],
    section: str | None,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
) -> str:
    """Choose the most specific adequately populated scope."""

    for candidate in _scope_candidates(profile, section):
        block = profile["scopes"].get(candidate)
        if block is not None and int(block.get("n_samples", 0)) >= min_group_n:
            return candidate
    return ALL_SCOPE


def baseline_for(
    profile: Mapping[str, Any],
    scope: str,
    feature: str,
) -> tuple[str, Mapping[str, Any] | None]:
    """Return ``(scope_used, baseline)``, falling back to ``__all__``."""

    block = profile["scopes"].get(scope, {})
    baseline = block.get("baselines", {}).get(feature)
    if baseline is not None and int(baseline.get("n_values", 0)) > 0:
        return scope, baseline
    pooled = profile["scopes"][ALL_SCOPE]["baselines"].get(feature)
    return ALL_SCOPE, pooled


def percentile_from_grid(
    value: float,
    grid: list[Any],
    probabilities: list[Any],
) -> float:
    """Approximate empirical percentile by interpolating a quantile grid."""

    if not math.isfinite(value):
        return math.nan
    points = np.asarray([_num(item) for item in grid], dtype=float)
    probs = np.asarray([_num(item) for item in probabilities], dtype=float)
    if len(points) != len(probs) or len(points) < 2:
        return math.nan
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(probs)):
        return math.nan
    if float(np.max(points) - np.min(points)) <= 1e-12:
        return math.nan
    return float(np.interp(value, points, probs * 100.0))


def _usable_scale(
    scale: float,
    median: float,
    fallback_scale: float,
    baseline_n: int = 0,
    min_scale_n: int = MIN_SCALE_N,
) -> tuple[float, bool, str]:
    """Return a usable scale, its source, and whether it was substituted.

    Small section baselines can produce a tiny MAD and therefore an unstable
    robust z.  When the baseline has fewer than ``min_scale_n`` values, the
    pooled scale is used if it is larger.  This is a documented heuristic, not
    a distributional correction.
    """

    section_scale = scale if math.isfinite(scale) and scale > 0 else math.nan
    pooled_scale = (
        fallback_scale
        if math.isfinite(fallback_scale) and fallback_scale > 0
        else math.nan
    )
    if baseline_n >= min_scale_n and math.isfinite(section_scale):
        return float(section_scale), False, "section"
    if math.isfinite(pooled_scale):
        if not math.isfinite(section_scale):
            return float(pooled_scale), True, "pooled"
        return (
            float(max(section_scale, pooled_scale)),
            section_scale < pooled_scale,
            "pooled_small_n",
        )
    if math.isfinite(section_scale):
        return float(section_scale), baseline_n < min_scale_n, "section_small_n"
    if math.isfinite(median):
        return max(abs(median) * 1e-6, 1e-9), True, "floor"
    return 1e-9, True, "floor"


def _explanation(
    feature: str,
    value: float,
    baseline: Mapping[str, Any] | None,
    z_value: float,
    percentile: float,
) -> str:
    definition = FEATURE_BY_NAME[feature]
    if baseline is None:
        return f"{feature}: no baseline available. {definition.definition}"
    median = _num(baseline.get("median"))
    low = _num(baseline.get("ci_low"))
    high = _num(baseline.get("ci_high"))
    unit = baseline.get("unit") or definition.unit
    base = (
        f"{feature} = {value:.4g} {unit}; author baseline median "
        f"{median:.4g} (95% CI {low:.4g}–{high:.4g})"
    )
    if math.isfinite(z_value):
        direction = "above" if z_value > 0 else "below"
        percentile_text = (
            f"; approximate percentile {percentile:.0f}%"
            if math.isfinite(percentile)
            else ""
        )
        return (
            f"{base}; observed value is {direction} the baseline by "
            f"{abs(z_value):.2f} robust SD (z={z_value:+.2f})"
            f"{percentile_text}."
        )
    return f"{base}; baseline scale is degenerate, so no robust z is reported."


def compare_features(
    values: Mapping[str, Any],
    profile: Mapping[str, Any],
    section: str | None = None,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    target_id: str = "",
    target_path: str = "",
) -> pd.DataFrame:
    """Compare one feature mapping with a stylometric profile."""

    scope = choose_scope(profile, section, min_group_n=min_group_n)
    section_label = section or "all"
    rows: list[dict[str, Any]] = []
    for feature in profile.get("feature_names", []):
        value = _num(values.get(feature))
        if not math.isfinite(value):
            continue
        scope_used, baseline = baseline_for(profile, scope, feature)
        if baseline is None:
            continue
        median = _num(baseline.get("median"))
        scale = _num(baseline.get("scale"))
        pooled_baseline = profile["scopes"][ALL_SCOPE]["baselines"].get(feature)
        fallback_scale = (
            _num(pooled_baseline.get("scale")) if pooled_baseline else math.nan
        )
        baseline_n = int(baseline.get("n_values", 0))
        scale, scale_fallback, scale_source = _usable_scale(
            scale,
            median,
            fallback_scale,
            baseline_n=baseline_n,
            min_scale_n=int(profile.get("min_group_n", MIN_SCALE_N)) + 2,
        )
        z_value = (
            (value - median) / scale
            if math.isfinite(median) and math.isfinite(scale) and scale > 0
            else math.nan
        )
        percentile = percentile_from_grid(
            value,
            baseline.get("quantiles", []),
            profile.get("quantile_probs", []),
        )
        abs_z = abs(z_value) if math.isfinite(z_value) else math.nan
        if not math.isfinite(z_value):
            direction = "unknown"
        elif abs_z < 1:
            direction = "within 1 robust SD"
        elif z_value > 0:
            direction = "above baseline"
        else:
            direction = "below baseline"
        rows.append(
            {
                "target_id": target_id,
                "target_path": target_path,
                "target_section": section_label,
                "profile_scope": scope_used,
                "feature": feature,
                "feature_group": baseline.get("feature_group"),
                "length_mechanical": bool(
                    FEATURE_BY_NAME[feature].length_mechanical
                ),
                "observed_value": value,
                "baseline_median": median,
                "baseline_ci_low": _num(baseline.get("ci_low")),
                "baseline_ci_high": _num(baseline.get("ci_high")),
                "baseline_scale": scale,
                "scale_fallback": scale_fallback,
                "scale_source": scale_source,
                "baseline_n": baseline_n,
                "robust_z": z_value,
                "abs_z": abs_z,
                "approx_percentile": percentile,
                "direction": direction,
                "is_extreme_2sd": bool(math.isfinite(abs_z) and abs_z >= 2.0),
                "definition": baseline.get("definition")
                or FEATURE_BY_NAME[feature].definition,
                "formula": baseline.get("formula")
                or FEATURE_BY_NAME[feature].formula,
                "unit": baseline.get("unit") or FEATURE_BY_NAME[feature].unit,
                "explanation": _explanation(
                    feature, value, baseline, z_value, percentile
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.sort_values(
        "abs_z", ascending=False, na_position="last"
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result


def summarize_comparison(
    comparison: pd.DataFrame,
    reference_distances: list[float] | None = None,
    target_id: str = "",
    target_path: str = "",
    target_section: str = "",
) -> dict[str, Any]:
    """Summarise a comparison without turning it into a probability."""

    work = comparison[np.isfinite(comparison["abs_z"])] if not comparison.empty else comparison
    if work is None or work.empty:
        return {
            "target_id": target_id,
            "target_path": target_path,
            "target_section": target_section,
            "n_features": 0,
            "n_features_all": 0,
            "median_abs_z": math.nan,
            "median_abs_z_all": math.nan,
            "p90_abs_z": math.nan,
            "max_abs_z": math.nan,
            "frac_within_2sd": math.nan,
            "n_extreme_2sd": 0,
            "profile_distance": math.nan,
            "profile_distance_all": math.nan,
            "distance_percentile": math.nan,
            "consistency_band": "uncalibrated",
            "top_feature": "",
            "top_feature_all": "",
            "top_definition": "",
        }
    style = work[~work["length_mechanical"]] if "length_mechanical" in work else work
    if style.empty:
        style = work
    abs_values = style["abs_z"].to_numpy(dtype=float)
    all_abs_values = work["abs_z"].to_numpy(dtype=float)
    distance = float(np.median(abs_values))
    all_distance = float(np.median(all_abs_values))
    percentile = math.nan
    if reference_distances:
        reference = _finite(reference_distances)
        if len(reference):
            percentile = float(100.0 * np.mean(reference <= distance))
    if not math.isfinite(percentile):
        band = "uncalibrated"
    elif percentile <= 50:
        band = "within lower half of own documents"
    elif percentile <= 90:
        band = "within upper range of own documents"
    elif percentile <= 95:
        band = "outside 90% of own documents"
    else:
        band = "outside 95% of own documents"
    top = style.iloc[0]
    top_all = work.iloc[0]
    return {
        "target_id": target_id,
        "target_path": target_path,
        "target_section": target_section,
        "n_features": int(len(style)),
        "n_features_all": int(len(work)),
        "median_abs_z": distance,
        "median_abs_z_all": all_distance,
        "p90_abs_z": float(np.quantile(abs_values, 0.90)),
        "max_abs_z": float(np.max(abs_values)),
        "frac_within_2sd": float(np.mean(abs_values <= 2.0)),
        "n_extreme_2sd": int(np.sum(abs_values >= 2.0)),
        "profile_distance": distance,
        "profile_distance_all": all_distance,
        "distance_percentile": percentile,
        "consistency_band": band,
        "top_feature": str(top["feature"]),
        "top_feature_all": str(top_all["feature"]),
        "top_definition": str(top["definition"]),
    }


def compare_text(
    text: str,
    profile: Mapping[str, Any],
    nlp,
    section: str | None = None,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    reference_distances: list[float] | None = None,
    target_id: str = "",
    target_path: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract features from a text and compare them with a profile."""

    values = extract_features(text, nlp)
    comparison = compare_features(
        values,
        profile,
        section=section,
        min_group_n=min_group_n,
        target_id=target_id,
        target_path=target_path,
    )
    summary = summarize_comparison(
        comparison,
        reference_distances=reference_distances,
        target_id=target_id,
        target_path=target_path,
        target_section=section or "all",
    )
    return comparison, summary


def compare_manifest(
    manifest_path: str | Path,
    profile: Mapping[str, Any],
    nlp,
    min_group_n: int = DEFAULT_MIN_GROUP_N,
    reference_distances: list[float] | None = None,
    limit: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare every manifest row with a profile."""

    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    if limit:
        manifest = manifest.head(limit)
    summaries: list[dict[str, Any]] = []
    explanations: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    for row in manifest.to_dict("records"):
        try:
            text = read_text_file(
                resolve_text_path(manifest_path, row["text_path"])
            )
            comparison, summary = compare_text(
                text,
                profile,
                nlp,
                section=row.get("section") or None,
                min_group_n=min_group_n,
                reference_distances=reference_distances,
                target_id=str(row["doc_id"]),
                target_path=str(row["text_path"]),
            )
        except Exception as exc:
            errors.append(
                {
                    "doc_id": str(row.get("doc_id", "")),
                    "text_path": str(row.get("text_path", "")),
                    "error": str(exc),
                }
            )
            continue
        summaries.append(summary)
        if not comparison.empty:
            explanations.append(comparison)
    summary_frame = pd.DataFrame(summaries)
    explanation_frame = (
        pd.concat(explanations, ignore_index=True)
        if explanations
        else pd.DataFrame()
    )
    error_frame = pd.DataFrame(errors)
    return summary_frame, explanation_frame, error_frame


def _baseline_params(
    values: Any, min_values: int
) -> tuple[float, float, int] | None:
    finite = _finite(values)
    if len(finite) < min_values:
        return None
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    q25, q75 = np.quantile(finite, [0.25, 0.75])
    scale = robust_scale(median, mad, float(q75 - q25))
    return median, scale, len(finite)


def internal_consistency(
    features: pd.DataFrame,
    profile: Mapping[str, Any],
    min_group_n: int = DEFAULT_MIN_GROUP_N,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-document-out consistency and pairwise document distances."""

    author = _author_frame(features, profile["author_id"])
    documents = document_key_series(author).astype(str)
    unique_documents = sorted(documents.unique())
    group_by = profile.get("group_by")
    group_col = (
        group_by
        if group_by not in (None, "none") and group_by in author.columns
        else None
    )
    labels = (
        author[group_col].fillna("unknown").astype(str).str.strip()
        if group_col
        else pd.Series([ALL_SCOPE] * len(author), index=author.index)
    )
    labels = labels.where(labels.ne(""), "unknown")
    feature_names = [
        feature for feature in profile.get("feature_names", [])
        if feature in author.columns
    ]

    record_rows: list[dict[str, Any]] = []
    for document in unique_documents:
        document_mask = documents == document
        document_labels = labels.loc[document_mask]
        for label in sorted(document_labels.unique()):
            section_frames = author.loc[
                document_mask & labels.eq(label)
            ]
            for feature in feature_names:
                target_values = _finite(
                    pd.to_numeric(section_frames[feature], errors="coerce")
                )
                if not len(target_values):
                    continue
                target_value = float(np.median(target_values))
                # Same-section baseline excluding the current document.
                section_values = author.loc[
                    (labels == label) & (documents != document), feature
                ] if label != ALL_SCOPE else author.loc[
                    documents != document, feature
                ]
                params = _baseline_params(section_values, min_group_n)
                scope_used = label
                self_inclusive = False
                if params is None and label != ALL_SCOPE:
                    params = _baseline_params(
                        author.loc[documents != document, feature], min_group_n
                    )
                    scope_used = ALL_SCOPE
                if params is None:
                    full = profile["scopes"][ALL_SCOPE]["baselines"].get(feature)
                    if full is None:
                        continue
                    params = (
                        _num(full.get("median")),
                        _num(full.get("scale")),
                        int(full.get("n_values", 0)),
                    )
                    self_inclusive = True
                baseline_median, scale, baseline_n = params
                full = profile["scopes"][ALL_SCOPE]["baselines"].get(feature)
                fallback_scale = _num(full.get("scale")) if full else math.nan
                scale, scale_fallback, scale_source = _usable_scale(
                    scale,
                    baseline_median,
                    fallback_scale,
                    baseline_n=baseline_n,
                    min_scale_n=int(profile.get("min_group_n", MIN_SCALE_N)) + 2,
                )
                self_inclusive = self_inclusive or scale_fallback
                z_value = (
                    (target_value - baseline_median) / scale
                    if math.isfinite(baseline_median)
                    and math.isfinite(scale)
                    and scale > 0
                    else math.nan
                )
                record_rows.append(
                    {
                        "document_id": document,
                        "section": label,
                        "feature": feature,
                        "observed_value": target_value,
                        "baseline_median": baseline_median,
                        "baseline_scale": scale,
                        "baseline_n": baseline_n,
                        "profile_scope": scope_used,
                        "self_inclusive": self_inclusive,
                        "scale_fallback": scale_fallback,
                        "scale_source": scale_source,
                        "length_mechanical": FEATURE_BY_NAME[feature].length_mechanical,
                        "robust_z": z_value,
                        "abs_z": abs(z_value) if math.isfinite(z_value) else math.nan,
                    }
                )

    records = pd.DataFrame(record_rows)
    distance_rows: list[dict[str, Any]] = []
    for document in unique_documents:
        subset = records.loc[records["document_id"] == document] if not records.empty else records
        finite = subset[np.isfinite(subset["abs_z"])] if not subset.empty else subset
        if finite is None or finite.empty:
            distance_rows.append(
                {
                    "document_id": document,
                    "n_sections": int(labels.loc[documents == document].nunique()),
                    "n_features": 0,
                    "n_features_all": 0,
                    "n_self_inclusive": 0,
                    "median_abs_z": math.nan,
                    "median_abs_z_all": math.nan,
                    "p90_abs_z": math.nan,
                    "max_abs_z": math.nan,
                    "frac_within_2sd": math.nan,
                    "distance_percentile": math.nan,
                    "top_feature": "",
                }
            )
            continue
        style = finite[~finite["length_mechanical"]] if "length_mechanical" in finite else finite
        if style.empty:
            style = finite
        values = style["abs_z"].to_numpy(dtype=float)
        all_values = finite["abs_z"].to_numpy(dtype=float)
        top = style.sort_values("abs_z", ascending=False).iloc[0]
        distance_rows.append(
            {
                "document_id": document,
                "n_sections": int(labels.loc[documents == document].nunique()),
                "n_features": int(style["feature"].nunique()),
                "n_features_all": int(finite["feature"].nunique()),
                "n_self_inclusive": int(finite["self_inclusive"].sum()),
                "median_abs_z": float(np.median(values)),
                "median_abs_z_all": float(np.median(all_values)),
                "p90_abs_z": float(np.quantile(values, 0.90)),
                "max_abs_z": float(np.max(values)),
                "frac_within_2sd": float(np.mean(values <= 2.0)),
                "distance_percentile": math.nan,
                "top_feature": str(top["feature"]),
            }
        )
    distances = pd.DataFrame(distance_rows)
    if not distances.empty:
        finite_distances = distances["median_abs_z"].to_numpy(dtype=float)
        distances["distance_percentile"] = [
            100.0 * float(np.mean(finite_distances <= value))
            if math.isfinite(value)
            else math.nan
            for value in finite_distances
        ]
        distances = distances.sort_values(
            "median_abs_z", ascending=False, na_position="last"
        ).reset_index(drop=True)

    medians = (
        author.groupby(documents)[feature_names].median()
        if feature_names
        else pd.DataFrame(index=pd.Index(unique_documents, name="document_id"))
    )
    medians.index.name = "document_id"

    style_features = [
        feature for feature in profile.get("style_feature_names", feature_names)
        if feature in feature_names
    ]
    if not style_features:
        style_features = feature_names
    scale_values: dict[str, float] = {}
    pooled = profile["scopes"][ALL_SCOPE]["baselines"]
    for feature in style_features:
        baseline = pooled.get(feature)
        if baseline is not None:
            scale_values[feature] = _num(baseline.get("scale"))
    matrix = pd.DataFrame(
        math.nan,
        index=pd.Index(unique_documents, name="document_id"),
        columns=unique_documents,
    )
    for left in unique_documents:
        matrix.at[left, left] = 0.0
        for right in unique_documents:
            if left >= right:
                continue
            differences = []
            for feature in style_features:
                scale = scale_values.get(feature, math.nan)
                if not math.isfinite(scale) or scale <= 0:
                    continue
                left_value = medians.at[left, feature]
                right_value = medians.at[right, feature]
                if math.isfinite(left_value) and math.isfinite(right_value):
                    differences.append(abs(float(left_value) - float(right_value)) / scale)
            value = float(np.median(differences)) if differences else math.nan
            matrix.at[left, right] = value
            matrix.at[right, left] = value
    return distances, matrix, medians


def _md_table(frame: pd.DataFrame, columns: list[str], max_rows: int = 15) -> str:
    from .report import md_table

    return md_table(frame, columns=columns, max_rows=max_rows)


def write_stylometry_report(
    path: str | Path,
    profile: Mapping[str, Any],
    distances: pd.DataFrame,
    matrix: pd.DataFrame,
    target_summaries: pd.DataFrame,
    explanations: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> Path:
    """Write a Markdown report for a stylometry run."""

    path = Path(path)
    profile_meta = profile.get("metadata", {})
    lines = [
        f"# Personal Stylometry Report — `{profile.get('author_id', 'NA')}`",
        "",
        f"- Profile schema: `{profile.get('schema', 'NA')}`",
        f"- Author documents: **{profile_meta.get('n_documents', 'NA')}**; "
        f"samples: **{profile_meta.get('n_samples', 'NA')}**; "
        f"words: **{profile_meta.get('total_words', 'NA')}**.",
        f"- Grouping: `{profile.get('group_by', 'none')}`; scope count: "
        f"**{len(profile.get('scopes', {}))}**.",
        "",
        "> Descriptive only. Robust z-scores, profile distances, and percentiles "
        "are deviation measures, not authorship or AI-origin probabilities.",
        "",
    ]
    warning = profile_meta.get("warning")
    if warning:
        lines += [f"**Caution:** {warning}", ""]

    lines += [
        "## 1. Internal consistency (leave-one-document-out)",
        "",
    ]
    if distances.empty:
        lines.append("_No internal consistency results._")
    else:
        lines += [
            _md_table(
                distances,
                [
                    "document_id", "n_sections", "n_features",
                    "median_abs_z", "p90_abs_z", "max_abs_z",
                    "frac_within_2sd", "distance_percentile", "top_feature",
                ],
                max_rows=20,
            ),
            "",
            "The pairwise document distance matrix is in `consistency_matrix.csv` "
            "(median standardized feature difference; 0 means identical on the "
            "available profile features).",
        ]
    lines += ["", "## 2. Target checks", ""]
    if target_summaries.empty:
        lines.append(
            "_No target text supplied. Use `--text` or `--target-manifest` to "
            "check new writing against this profile._"
        )
    else:
        lines += [
            _md_table(
                target_summaries,
                [
                    "target_id", "target_section", "n_features",
                    "median_abs_z", "max_abs_z", "distance_percentile",
                    "consistency_band", "top_feature",
                ],
                max_rows=20,
            ),
            "",
            "`distance_percentile` compares the target's profile distance with "
            "the author's own leave-one-document-out distances; it is an "
            "empirical calibration, not a probability.",
        ]
        if not explanations.empty:
            lines += ["", "### Largest feature deviations", ""]
            top = explanations.sort_values(
                "abs_z", ascending=False, na_position="last"
            ).head(12)
            lines.append(
                _md_table(
                    top,
                    [
                        "target_id", "feature", "observed_value",
                        "baseline_median", "robust_z", "approx_percentile",
                        "direction",
                    ],
                    max_rows=12,
                )
            )
            lines += [
                "",
                "**Explanation examples**",
                "",
            ]
            for _, row in top.head(5).iterrows():
                lines.append(
                    f"- **{row['feature']}** — {row['explanation']}"
                )
            lines += [
                "",
                "Full feature-level explanations are in "
                "`target_feature_explanations.csv`.",
            ]
    lines += [
        "",
        "## 3. Interpretation guardrails",
        "",
        "1. A profile describes observed samples, not an author's true style distribution.",
        "2. Sections from the same document are not independent observations.",
        "3. Percentiles are interpolated from a 21-point quantile grid and are approximate.",
        "4. Pairwise distances pool sections; section composition can confound comparisons.",
        "5. Small section baselines use a pooled scale when the section scale is unstable; see `scale_source` in the explanations CSV.",
        "6. A distance band is descriptive; it is not evidence of authorship or AI origin.",
        "",
        "## 4. Output files",
        "",
    ]
    for name, filename in metadata.get("outputs", {}).items():
        lines.append(f"- `{filename}` — {name.replace('_', ' ')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _html_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return "—"
        return f"{numeric:.4g}"
    return html.escape(str(value))


def _html_table(
    frame: pd.DataFrame,
    columns: list[str],
    max_rows: int = 15,
) -> str:
    if frame is None or frame.empty:
        return '<p class="muted">No eligible data.</p>'
    selected = [column for column in columns if column in frame.columns]
    if not selected:
        return '<p class="muted">No eligible data.</p>'
    header = "".join(f"<th>{html.escape(column)}</th>" for column in selected)
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{_html_value(row[column])}</td>" for column in selected)
        + "</tr>"
        for _, row in frame.head(max_rows).iterrows()
    )
    more = (
        f'<p class="muted">… {len(frame) - max_rows} more row(s) in the CSV.</p>'
        if len(frame) > max_rows
        else ""
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>{more}"


def _fig_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _stylometry_figures(
    profile: Mapping[str, Any],
    distances: pd.DataFrame,
    matrix: pd.DataFrame,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures: dict[str, str] = {}
    if not matrix.empty:
        fig, axis = plt.subplots(
            figsize=(max(5.0, 0.45 * len(matrix) + 2), max(4.0, 0.4 * len(matrix) + 2))
        )
        image = axis.imshow(
            matrix.to_numpy(dtype=float),
            cmap="YlOrRd",
            interpolation="nearest",
        )
        axis.set_xticks(range(len(matrix)))
        axis.set_yticks(range(len(matrix)))
        axis.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=7)
        axis.set_yticklabels(matrix.index, fontsize=7)
        axis.set_title("Pairwise document distance", fontsize=10)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        figures["matrix"] = _fig_base64(fig)

    if not distances.empty:
        ordered = distances.sort_values("median_abs_z", ascending=True)
        fig, axis = plt.subplots(figsize=(7, max(3.0, 0.35 * len(ordered) + 1.5)))
        axis.barh(
            ordered["document_id"].astype(str),
            ordered["median_abs_z"],
            color="#6b8e6b",
        )
        axis.set_xlabel("median |robust z| (style features)")
        axis.set_title("Leave-one-document-out profile distance", fontsize=10)
        axis.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        figures["distances"] = _fig_base64(fig)

    scopes = profile.get("scopes", {})
    labels = list(scopes.keys())
    values = [int(scopes[label].get("n_samples", 0)) for label in labels]
    fig, axis = plt.subplots(figsize=(7, 3.0))
    axis.bar(labels, values, color="#8a6d3b")
    axis.set_ylabel("samples")
    axis.set_title("Profile scope coverage", fontsize=10)
    axis.tick_params(axis="x", labelrotation=30, labelsize=8)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    figures["scopes"] = _fig_base64(fig)
    return figures


def write_stylometry_html(
    path: str | Path,
    profile: Mapping[str, Any],
    distances: pd.DataFrame,
    matrix: pd.DataFrame,
    target_summaries: pd.DataFrame,
    explanations: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> Path:
    """Write a self-contained HTML stylometry report."""

    path = Path(path)
    figures = _stylometry_figures(profile, distances, matrix)
    meta = profile.get("metadata", {})
    cards = [
        ("Profile documents", meta.get("n_documents")),
        ("Profile samples", meta.get("n_samples")),
        ("Profile words", meta.get("total_words")),
        ("Core features", len(profile.get("feature_names", []))),
        ("Style features", len(profile.get("style_feature_names", []))),
        ("Target checks", len(target_summaries)),
    ]
    card_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{_html_value(value)}</div></div>'
        for label, value in cards
    )
    def figure(key: str, caption: str) -> str:
        encoded = figures.get(key)
        if not encoded:
            return ""
        return (
            f'<figure><img src="data:image/png;base64,{encoded}" '
            f'alt="{html.escape(caption)}"/><figcaption>{html.escape(caption)}</figcaption></figure>'
        )

    top_explanations = (
        explanations.sort_values("abs_z", ascending=False, na_position="last").head(15)
        if not explanations.empty
        else pd.DataFrame()
    )
    warning = meta.get("warning", "")
    warning_html = (
        f'<p class="warning"><strong>Caution:</strong> {html.escape(str(warning))}</p>'
        if warning
        else ""
    )
    css = """
    body{margin:0;background:#f4f6f8;color:#1f2933;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
    .wrap{max-width:1180px;margin:0 auto;padding:32px 22px 60px}
    header{border-bottom:3px solid #1f2933;padding-bottom:16px;margin-bottom:20px}
    h1{margin:0 0 6px;font-size:27px} h2{margin:28px 0 10px;font-size:19px}
    .sub{color:#52606d;font-size:13px}
    .banner{background:#fff8e1;border:1px solid #f0d58c;padding:10px 14px;border-radius:10px;margin:14px 0;font-size:13px}
    .warning{background:#fdecea;border:1px solid #f3b7b1;padding:10px 14px;border-radius:10px;font-size:13px}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
    .card{background:#fff;border:1px solid #d9e2ec;border-radius:12px;padding:14px}
    .label{color:#627d98;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
    .value{font-size:21px;font-weight:650;margin-top:4px}
    .panel{background:#fff;border:1px solid #d9e2ec;border-radius:14px;padding:18px;margin:14px 0;overflow:auto}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
    img{max-width:100%;height:auto;display:block}
    figure{margin:10px 0} figcaption{color:#627d98;font-size:12px;margin-top:5px}
    table{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0}
    th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e4e7eb;vertical-align:top}
    th{background:#f0f4f8;color:#334e68}
    .muted{color:#7b8794;font-size:12px}
    """
    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Stylometry — {html.escape(str(profile.get('author_id', 'profile')))}</title>
<style>{css}</style></head><body><div class="wrap">
<header><h1>Personal Stylometry Report — {html.escape(str(profile.get('author_id', 'NA')))}</h1>
<div class="sub">Section-stratified profile · exact feature definitions · leave-one-document-out consistency</div></header>
<div class="banner"><strong>Descriptive only.</strong> Profile distances and percentiles are deviation measures, not authorship or AI-origin probabilities.</div>
{warning_html}
<div class="cards">{card_html}</div>
<h2>1. Profile scope coverage</h2><div class="panel">
{figure('scopes', 'Profile scope coverage')}
{_html_table(profile_summary_frame(profile), ['scope','feature','feature_group','n_values','median','ci_low','ci_high'], 12)}
</div>
<h2>2. Internal consistency</h2><div class="panel">
<div class="grid"><div>{figure('matrix', 'Pairwise document distance')}</div><div>{figure('distances', 'Leave-one-document-out distance')}</div></div>
{_html_table(distances, ['document_id','n_sections','n_features','median_abs_z','p90_abs_z','max_abs_z','frac_within_2sd','distance_percentile','top_feature'], 20)}
</div>
<h2>3. Target checks</h2><div class="panel">
{_html_table(target_summaries, ['target_id','target_section','n_features','median_abs_z','max_abs_z','distance_percentile','consistency_band','top_feature'], 20)}
</div>
<h2>4. Largest feature deviations</h2><div class="panel">
{_html_table(top_explanations, ['target_id','feature','observed_value','baseline_median','robust_z','approx_percentile','direction'], 15)}
{('<ul>' + ''.join(f'<li><strong>{html.escape(str(row["feature"]))}</strong> — {html.escape(str(row["explanation"]))}</li>' for _, row in top_explanations.head(5).iterrows()) + '</ul>') if not top_explanations.empty else ''}
</div>
<h2>5. Guardrails</h2><div class="panel"><ol class="muted">
<li>A profile describes observed samples, not a true style distribution.</li>
<li>Sections from the same document are not independent observations.</li>
<li>Percentiles are interpolated from a 21-point quantile grid.</li>
<li>For an own document, prefer <code>document_distances.csv</code> over target checks.</li>
<li>Small section baselines use a pooled scale when the section scale is unstable.</li>
<li>No statistic here is an authorship or AI-origin probability.</li>
</ol></div>
<footer class="muted">Generated by academic-stats · {html.escape(str(metadata.get('created_utc', '')))}</footer>
</div></body></html>"""
    path.write_text(html_text, encoding="utf-8")
    return path

"""Leakage-aware benchmark evaluation for human/AI academic text.

The default classifier is a small L2 logistic regression implemented with
SciPy, plus an interpretable univariate baseline.  Documents, not sections,
are the cross-validation unit to reduce leakage from the same paper.
"""

from __future__ import annotations

import json
import math
import platform
import sys
import warnings
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu, rankdata

from . import __version__
from .benchmark import normalize_label
from .data import (
    DataValidationError,
    available_feature_columns,
    document_key_series,
    load_features,
    sha256_file,
)
from .definitions import FEATURE_BY_NAME
from .stats import benjamini_hochberg

BENCHMARK_EVAL_SCHEMA = "academic-stats-benchmark-eval/v1"
DEFAULT_SEED = 42


def _num(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _finite(values: Any) -> np.ndarray:
    array = _num(values).ravel()
    return array[np.isfinite(array)]


def roc_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    """Rank-based AUC with tie handling."""

    y = _num(y_true).astype(int)
    score = _num(y_score)
    mask = np.isfinite(score) & np.isin(y, [0, 1])
    y = y[mask]
    score = score[mask]
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = rankdata(score)
    auc = (float(np.sum(ranks[y == 1])) - positives * (positives + 1) / 2) / (
        positives * negatives
    )
    return float(auc)


def bootstrap_auc(
    y_true: Iterable[int],
    y_score: Iterable[float],
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    y = _num(y_true).astype(int)
    score = _num(y_score)
    mask = np.isfinite(score)
    y = y[mask]
    score = score[mask]
    if len(np.unique(y)) < 2 or n_boot <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(y), len(y))
        if len(np.unique(y[indices])) < 2:
            continue
        estimates.append(roc_auc(y[indices], score[indices]))
    if len(estimates) < 2:
        return math.nan, math.nan
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def classification_metrics(
    y_true: Iterable[int], y_score: Iterable[float]
) -> dict[str, float]:
    y = _num(y_true).astype(int)
    score = _num(y_score)
    mask = np.isfinite(score) & np.isin(y, [0, 1])
    y = y[mask]
    score = score[mask]
    result = {
        "n": int(len(y)),
        "n_human": int(np.sum(y == 0)),
        "n_ai": int(np.sum(y == 1)),
        "prevalence": float(np.mean(y)) if len(y) else math.nan,
        "auc": roc_auc(y, score),
        "balanced_accuracy": math.nan,
        "accuracy": math.nan,
        "f1_ai": math.nan,
        "brier": math.nan,
    }
    if not len(y):
        return result
    predicted = (score >= 0.5).astype(int)
    result["accuracy"] = float(np.mean(predicted == y))
    recalls = []
    for label in (0, 1):
        mask_label = y == label
        if np.any(mask_label):
            recalls.append(float(np.mean(predicted[mask_label] == label)))
    if len(recalls) == 2:
        result["balanced_accuracy"] = float(np.mean(recalls))
    true_positive = int(np.sum((predicted == 1) & (y == 1)))
    false_positive = int(np.sum((predicted == 1) & (y == 0)))
    false_negative = int(np.sum((predicted == 0) & (y == 1)))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    result["f1_ai"] = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    result["brier"] = float(np.mean((score - y) ** 2))
    return result


def _label_vector(df: pd.DataFrame) -> np.ndarray:
    if "label_binary" in df.columns:
        labels = pd.to_numeric(df["label_binary"], errors="coerce")
        if labels.notna().all() and labels.isin([0, 1]).all():
            return labels.to_numpy(dtype=int)
    if "label" not in df.columns:
        raise DataValidationError("Benchmark features need a label or label_binary column.")
    normalized = [
        label
        for label in (
            normalize_label(value) for value in df["label"].astype(str)
        )
    ]
    return np.asarray([1 if label == "ai" else 0 for label in normalized], dtype=int)


def load_benchmark_features(
    features_path: str | Path,
    ppl_path: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load feature table, labels, and optional PPL columns."""

    df = load_features(features_path)
    df["y"] = _label_vector(df)
    df = df.loc[df["y"].isin([0, 1])].copy()
    if df.empty:
        raise DataValidationError("No labelled benchmark rows remain.")
    if df["y"].nunique() < 2:
        raise DataValidationError(
            "Benchmark needs both human and AI labelled samples."
        )
    features = available_feature_columns(df)
    if ppl_path:
        ppl_file = Path(ppl_path)
        if ppl_file.is_dir():
            ppl_file = ppl_file / "ppl_samples.csv"
        if not ppl_file.exists():
            raise DataValidationError(f"PPL file not found: {ppl_file}")
        ppl = pd.read_csv(ppl_file, dtype={"doc_id": str})
        keep = [column for column in ("doc_id", "ppl", "bits_per_token", "mean_logprob") if column in ppl.columns]
        ppl = ppl[keep].drop_duplicates("doc_id")
        df = df.merge(ppl, on="doc_id", how="left")
        for column in ("ppl", "bits_per_token", "mean_logprob"):
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
                if column not in features:
                    features.append(column)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce")
    return df, features


def _feature_group(feature: str) -> str:
    if feature in FEATURE_BY_NAME:
        return FEATURE_BY_NAME[feature].group
    if feature in {"ppl", "bits_per_token", "mean_logprob"}:
        return "language_model"
    return "other"


def _is_length_mechanical(feature: str) -> bool:
    return bool(FEATURE_BY_NAME.get(feature) and FEATURE_BY_NAME[feature].length_mechanical)


def separability_table(
    df: pd.DataFrame,
    features: Sequence[str],
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Univariate human/AI separation with AUC CI and BH-FDR."""

    y = df["y"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for feature in features:
        values = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
        human = values[(y == 0) & np.isfinite(values)]
        ai = values[(y == 1) & np.isfinite(values)]
        if len(human) < 3 or len(ai) < 3:
            continue
        auc = roc_auc(y, values)
        low, high = bootstrap_auc(y, values, n_boot=n_boot, seed=seed)
        try:
            p_value = float(mannwhitneyu(human, ai, alternative="two-sided").pvalue)
        except ValueError:
            p_value = math.nan
        rows.append(
            {
                "feature": feature,
                "feature_group": _feature_group(feature),
                "length_mechanical": _is_length_mechanical(feature),
                "n_human": len(human),
                "n_ai": len(ai),
                "median_human": float(np.median(human)),
                "median_ai": float(np.median(ai)),
                "auc": auc,
                "auc_ci_low": low,
                "auc_ci_high": high,
                "cliffs_delta": 2.0 * auc - 1.0 if np.isfinite(auc) else math.nan,
                "p_value": p_value,
                "direction": (
                    "higher in AI"
                    if np.isfinite(auc) and auc > 0.5
                    else "lower in AI"
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy())
    result["abs_auc_distance"] = (result["auc"] - 0.5).abs()
    return result.sort_values(
        "abs_auc_distance", ascending=False, na_position="last"
    ).reset_index(drop=True)


def _fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - medians), axis=0)
        q25 = np.nanpercentile(X, 25, axis=0)
        q75 = np.nanpercentile(X, 75, axis=0)
        std = np.nanstd(X, axis=0)
    scales = 1.4826 * mad
    fallback = (q75 - q25) / 1.349
    scales = np.where(scales > 1e-12, scales, fallback)
    scales = np.where(scales > 1e-12, scales, std)
    scales = np.where(scales > 1e-12, scales, 1.0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    has_values = np.any(np.isfinite(X), axis=0)
    keep = has_values & np.isfinite(scales) & (scales > 1e-12)
    return medians, scales, keep


def _transform(
    X: np.ndarray,
    medians: np.ndarray,
    scales: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    transformed = (X[:, keep] - medians[keep]) / scales[keep]
    transformed = np.nan_to_num(transformed, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(transformed, -10.0, 10.0)


def _fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
) -> np.ndarray | None:
    if len(np.unique(y)) < 2:
        return None
    n, p = X.shape
    design = np.column_stack([np.ones(n), X])

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        logits = design @ weights
        probabilities = expit(logits)
        epsilon = 1e-12
        loss = -np.mean(
            y * np.log(probabilities + epsilon)
            + (1 - y) * np.log(1 - probabilities + epsilon)
        )
        loss += 0.5 * l2 * float(np.sum(weights[1:] ** 2))
        gradient = design.T @ (probabilities - y) / n
        gradient[1:] += l2 * weights[1:]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(p + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not np.all(np.isfinite(result.x)):
        return None
    return np.asarray(result.x, dtype=float)


def _predict_logistic(weights: np.ndarray | None, X: np.ndarray) -> np.ndarray:
    if weights is None:
        return np.full(len(X), 0.5)
    design = np.column_stack([np.ones(len(X)), X])
    return expit(design @ weights)


def _fit_univariate(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the strongest standardized median differences on training data."""

    human = X[y == 0]
    ai = X[y == 1]
    if not len(human) or not len(ai):
        return np.array([], dtype=int), np.array([], dtype=float)
    differences = np.median(ai, axis=0) - np.median(human, axis=0)
    order = np.argsort(-np.abs(differences))[: max(1, min(k, X.shape[1]))]
    directions = np.sign(differences[order])
    directions[directions == 0] = 1.0
    return order.astype(int), directions


def _predict_univariate(
    X: np.ndarray,
    indices: np.ndarray,
    directions: np.ndarray,
) -> np.ndarray:
    if not len(indices):
        return np.full(len(X), 0.5)
    score = X[:, indices] @ directions / len(indices)
    return expit(score)


def _group_folds(groups: Sequence[str], n_splits: int, seed: int):
    unique = sorted({str(group) for group in groups})
    k = min(max(2, n_splits), len(unique))
    if k < 2:
        raise DataValidationError("Grouped cross-validation needs at least two groups.")
    rng = np.random.default_rng(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)
    assignment = {group: index % k for index, group in enumerate(shuffled)}
    group_array = np.asarray([str(group) for group in groups])
    for fold in range(k):
        train = np.asarray([assignment[group] != fold for group in group_array])
        test = ~train
        if np.any(train) and np.any(test):
            yield train, test


def cross_validated_predictions(
    df: pd.DataFrame,
    features: Sequence[str],
    group_column: str = "document_id",
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Out-of-fold logistic and univariate scores, grouped by document."""

    work = df.copy()
    if group_column not in work.columns:
        group_column = "document_id" if "document_id" in work.columns else "doc_id"
    groups = work[group_column].fillna(work["doc_id"]).astype(str)
    y = work["y"].to_numpy(dtype=int)
    X = work[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    logistic_scores = np.full(len(work), np.nan)
    univariate_scores = np.full(len(work), np.nan)
    for train_index, test_index in _group_folds(groups, n_splits, seed):
        if len(np.unique(y[train_index])) < 2:
            continue
        medians, scales, keep = _fit_scaler(X[train_index])
        X_train = _transform(X[train_index], medians, scales, keep)
        X_test = _transform(X[test_index], medians, scales, keep)
        weights = _fit_logistic(X_train, y[train_index])
        logistic_scores[test_index] = _predict_logistic(weights, X_test)
        indices, directions = _fit_univariate(X_train, y[train_index])
        univariate_scores[test_index] = _predict_univariate(
            X_test, indices, directions
        )
    return pd.DataFrame(
        {
            "doc_id": work["doc_id"].astype(str),
            "document_id": groups.to_numpy(),
            "y": y,
            "score_logistic": logistic_scores,
            "score_univariate": univariate_scores,
        }
    )


def _metrics_rows(
    predictions: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, column in (
        ("logistic", "score_logistic"),
        ("univariate", "score_univariate"),
    ):
        metrics = classification_metrics(
            predictions["y"], predictions[column]
        )
        low, high = bootstrap_auc(
            predictions["y"], predictions[column], n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "model": model,
                **metrics,
                "auc_ci_low": low,
                "auc_ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def length_band_analysis(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    work = df[["doc_id", "word_count"]].copy()
    work["word_count"] = pd.to_numeric(work["word_count"], errors="coerce")
    work = work.dropna(subset=["word_count"])
    if work.empty:
        return pd.DataFrame()
    work["length_band"] = pd.qcut(
        work["word_count"].rank(method="first"),
        q=4,
        labels=["Q1_shortest", "Q2", "Q3", "Q4_longest"],
    )
    merged = predictions.merge(work, on="doc_id", how="inner")
    rows: list[dict[str, Any]] = []
    for band, subset in merged.groupby("length_band", observed=True, sort=True):
        for model, column in (
            ("logistic", "score_logistic"),
            ("univariate", "score_univariate"),
        ):
            metrics = classification_metrics(subset["y"], subset[column])
            rows.append(
                {
                    "length_band": str(band),
                    "model": model,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def leave_one_group_out(
    df: pd.DataFrame,
    features: Sequence[str],
    group_column: str,
    n_boot: int = 200,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    if group_column not in df.columns:
        return pd.DataFrame()
    groups = df[group_column].fillna("unknown").astype(str)
    unique = sorted(groups.unique())
    if len(unique) < 2:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    y = df["y"].to_numpy(dtype=int)
    X = df[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    for held_out in unique:
        test_mask = (groups == held_out).to_numpy()
        train_mask = ~test_mask
        if np.sum(test_mask) < 5 or len(np.unique(y[test_mask])) < 2:
            continue
        if len(np.unique(y[train_mask])) < 2:
            continue
        medians, scales, keep = _fit_scaler(X[train_mask])
        X_train = _transform(X[train_mask], medians, scales, keep)
        X_test = _transform(X[test_mask], medians, scales, keep)
        weights = _fit_logistic(X_train, y[train_mask])
        scores = _predict_logistic(weights, X_test)
        metrics = classification_metrics(y[test_mask], scores)
        low, high = bootstrap_auc(
            y[test_mask], scores, n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "grouping": group_column,
                "held_out": held_out,
                **metrics,
                "auc_ci_low": low,
                "auc_ci_high": high,
                "model": "logistic",
            }
        )
    return pd.DataFrame(rows)


def attack_analysis(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    n_boot: int = 200,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Attack slices as score shifts, not only within-slice AUC.

    RAID-style benchmarks often attack only machine-generated texts, so an
    attack slice may contain no human samples and AUC is undefined.  We report
    detection rate, mean AI score, and the shift relative to clean AI scores.
    """

    if "attack" not in df.columns:
        return pd.DataFrame()
    work = df[["doc_id", "attack"]].copy()
    work["attack"] = work["attack"].fillna("none").astype(str)
    merged = predictions.merge(work, on="doc_id", how="inner")
    rows: list[dict[str, Any]] = []
    for model, column in (
        ("logistic", "score_logistic"),
        ("univariate", "score_univariate"),
    ):
        clean_ai = merged.loc[
            (merged["attack"] == "none") & (merged["y"] == 1), column
        ]
        clean_human = merged.loc[
            (merged["attack"] == "none") & (merged["y"] == 0), column
        ]
        clean_ai_mean = float(clean_ai.mean()) if len(clean_ai) else math.nan
        clean_human_mean = (
            float(clean_human.mean()) if len(clean_human) else math.nan
        )
        for attack, subset in merged.groupby("attack", sort=True):
            ai_scores = subset.loc[subset["y"] == 1, column]
            metrics = classification_metrics(subset["y"], subset[column])
            low, high = bootstrap_auc(
                subset["y"], subset[column], n_boot=n_boot, seed=seed
            )
            mean_ai = float(ai_scores.mean()) if len(ai_scores) else math.nan
            rows.append(
                {
                    "attack": attack,
                    "model": model,
                    **metrics,
                    "detection_rate_ai": (
                        float((ai_scores >= 0.5).mean())
                        if len(ai_scores)
                        else math.nan
                    ),
                    "mean_score_ai": mean_ai,
                    "mean_score_clean_ai": clean_ai_mean,
                    "mean_score_human_clean": clean_human_mean,
                    "score_shift_vs_clean_ai": (
                        mean_ai - clean_ai_mean
                        if math.isfinite(mean_ai)
                        and math.isfinite(clean_ai_mean)
                        else math.nan
                    ),
                    "auc_ci_low": low,
                    "auc_ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def ablation_table(
    df: pd.DataFrame,
    features: Sequence[str],
    group_column: str = "document_id",
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    groups: dict[str, list[str]] = {}
    for feature in features:
        groups.setdefault(_feature_group(feature), []).append(feature)
    feature_sets: dict[str, list[str]] = {"all": list(features)}
    style = [feature for feature in features if not _is_length_mechanical(feature)]
    if style:
        feature_sets["style_only"] = style
    for group, group_features in groups.items():
        feature_sets[f"only_{group}"] = group_features
        remainder = [feature for feature in features if feature not in group_features]
        if remainder:
            feature_sets[f"without_{group}"] = remainder
    rows: list[dict[str, Any]] = []
    for name, selected in feature_sets.items():
        if not selected:
            continue
        predictions = cross_validated_predictions(
            df, selected, group_column=group_column, n_splits=n_splits, seed=seed
        )
        for model, column in (
            ("logistic", "score_logistic"),
            ("univariate", "score_univariate"),
        ):
            metrics = classification_metrics(predictions["y"], predictions[column])
            rows.append(
                {
                    "feature_set": name,
                    "n_features": len(selected),
                    "model": model,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in ("source", "domain", "section", "model", "attack", "language", "label"):
        if column in df.columns:
            for value, count in df[column].fillna("unknown").astype(str).value_counts().items():
                rows.append({"dimension": column, "value": value, "count": int(count)})
    lengths = pd.to_numeric(df["word_count"], errors="coerce").dropna()
    rows.extend(
        [
            {"dimension": "overall", "value": "n_samples", "count": int(len(df))},
            {
                "dimension": "overall",
                "value": "n_documents",
                "count": int(document_key_series(df).nunique()),
            },
            {
                "dimension": "length",
                "value": "median_words",
                "count": float(lengths.median()) if len(lengths) else math.nan,
            },
            {
                "dimension": "length",
                "value": "min_words",
                "count": float(lengths.min()) if len(lengths) else math.nan,
            },
            {
                "dimension": "length",
                "value": "max_words",
                "count": float(lengths.max()) if len(lengths) else math.nan,
            },
        ]
    )
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, path: Path) -> str | None:
    if frame is None or frame.empty:
        return None
    frame.to_csv(path, index=False)
    return path.name


def run_benchmark(
    features_path: str | Path,
    output_dir: str | Path,
    group_column: str = "document_id",
    n_splits: int = 5,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
    ppl_path: str | Path | None = None,
    run_ablations: bool = True,
    language: str | None = None,
) -> dict[str, Any]:
    """Run five benchmark experiment families plus ablations."""

    features_path = Path(features_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, features = load_benchmark_features(features_path, ppl_path=ppl_path)
    if language and "language" in df.columns:
        df = df.loc[df["language"].astype(str).str.lower() == str(language).lower()].copy()
        if df.empty:
            raise DataValidationError(
                f"No benchmark rows remain for language={language!r}."
            )
        if df["y"].nunique() < 2:
            raise DataValidationError(
                f"Language={language!r} does not contain both labels."
            )
    if not features:
        raise DataValidationError("No usable benchmark features found.")
    if group_column not in df.columns:
        group_column = "document_id" if "document_id" in df.columns else "doc_id"

    descriptives = _descriptives(df)
    separability = separability_table(df, features, n_boot=n_boot, seed=seed)
    predictions = cross_validated_predictions(
        df, features, group_column=group_column, n_splits=n_splits, seed=seed
    )
    model_metrics = _metrics_rows(predictions, n_boot=n_boot, seed=seed)
    length_bands = length_band_analysis(df, predictions)
    domain_transfer = leave_one_group_out(
        df, features, "domain", n_boot=min(n_boot, 200), seed=seed
    )
    section_transfer = leave_one_group_out(
        df, features, "section", n_boot=min(n_boot, 200), seed=seed
    )
    language_transfer = leave_one_group_out(
        df, features, "language", n_boot=min(n_boot, 200), seed=seed
    )
    attacks = attack_analysis(df, predictions, n_boot=min(n_boot, 200), seed=seed)
    ablations = (
        ablation_table(
            df, features, group_column=group_column, n_splits=n_splits, seed=seed
        )
        if run_ablations
        else pd.DataFrame()
    )

    outputs: dict[str, str | None] = {
        "descriptives": _write(descriptives, output_dir / "benchmark_descriptives.csv"),
        "separability": _write(separability, output_dir / "benchmark_separability.csv"),
        "model_metrics": _write(model_metrics, output_dir / "benchmark_model_metrics.csv"),
        "predictions": _write(predictions, output_dir / "benchmark_predictions.csv"),
        "length_bands": _write(length_bands, output_dir / "benchmark_length_bands.csv"),
        "domain_transfer": _write(domain_transfer, output_dir / "benchmark_domain_transfer.csv"),
        "section_transfer": _write(section_transfer, output_dir / "benchmark_section_transfer.csv"),
        "language_transfer": _write(language_transfer, output_dir / "benchmark_language_transfer.csv"),
        "attack": _write(attacks, output_dir / "benchmark_attack.csv"),
        "ablation": _write(ablations, output_dir / "benchmark_ablation.csv"),
    }
    warnings: list[str] = []
    syntax_features = [
        feature for feature in features
        if feature in FEATURE_BY_NAME and FEATURE_BY_NAME[feature].group == "syntax"
    ]
    if syntax_features and all(
        pd.to_numeric(df[feature], errors="coerce").notna().sum() == 0
        for feature in syntax_features
    ):
        warnings.append(
            "All syntax features are missing; install en_core_web_sm for the "
            "full feature set."
        )
    if "source" in df.columns and df["source"].nunique() == 1:
        warnings.append("Only one benchmark source is present.")
    if len(df) < 100:
        warnings.append("Fewer than 100 samples; estimates have wide uncertainty.")
    if df["y"].value_counts().min() < 10:
        warnings.append("At least one class has fewer than 10 samples.")
    if "synthetic" in " ".join(
        df.get("source", pd.Series(dtype=str)).astype(str).unique()
    ).lower():
        warnings.append(
            "Synthetic benchmark detected. Results validate the pipeline, not "
            "real-world detection performance."
        )
    metadata: dict[str, Any] = {
        "schema": BENCHMARK_EVAL_SCHEMA,
        "package_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "input": {
            "features": str(features_path.resolve()),
            "features_sha256": sha256_file(features_path),
            "ppl": str(Path(ppl_path).resolve()) if ppl_path else None,
        },
        "parameters": {
            "group_column": group_column,
            "n_splits": int(n_splits),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "run_ablations": bool(run_ablations),
            "language": language,
        },
        "counts": {
            "n_samples": int(len(df)),
            "n_documents": int(document_key_series(df).nunique()),
            "n_human": int((df["y"] == 0).sum()),
            "n_ai": int((df["y"] == 1).sum()),
            "n_features": len(features),
            "n_domains": int(df["domain"].nunique()) if "domain" in df.columns else 0,
            "n_sections": int(df["section"].nunique()) if "section" in df.columns else 0,
            "n_languages": int(df["language"].nunique()) if "language" in df.columns else 0,
        },
        "outputs": {key: value for key, value in outputs.items() if value},
        "warnings": warnings,
    }
    from .benchmark_report import write_benchmark_html, write_benchmark_report

    metadata["outputs"]["report"] = "benchmark_report.md"
    metadata["outputs"]["report_html"] = "benchmark_report.html"
    write_benchmark_report(
        output_dir / "benchmark_report.md",
        metadata=metadata,
        descriptives=descriptives,
        separability=separability,
        model_metrics=model_metrics,
        length_bands=length_bands,
        domain_transfer=domain_transfer,
        section_transfer=section_transfer,
        language_transfer=language_transfer,
        attacks=attacks,
        ablations=ablations,
    )
    write_benchmark_html(
        output_dir / "benchmark_report.html",
        metadata=metadata,
        descriptives=descriptives,
        separability=separability,
        model_metrics=model_metrics,
        length_bands=length_bands,
        domain_transfer=domain_transfer,
        section_transfer=section_transfer,
        attacks=attacks,
        ablations=ablations,
    )
    (output_dir / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return metadata

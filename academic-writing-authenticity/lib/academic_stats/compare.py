"""Group comparisons, length sensitivity, redundancy, and data quality.

All tests are exploratory.  P-values are reported with sample sizes, rank
effect sizes, bootstrap intervals, and Benjamini-Hochberg adjusted q-values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .data import available_feature_columns, document_key_series
from .definitions import FEATURE_BY_NAME, FEATURE_NAMES
from .stats import (
    DEFAULT_SEED,
    benjamini_hochberg,
    bootstrap_kruskal_epsilon,
    effect_size_label,
    finite_array,
    kruskal_effect,
    robust_summary,
    sensitivity_label,
    spearman_analysis,
)


def _group_labels(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"Feature table has no {column!r} column.")
    labels = df[column].fillna("unknown").astype(str).str.strip()
    return labels.where(labels.ne(""), "unknown")


def _group_comparison(
    df: pd.DataFrame,
    group_column: str,
    min_n: int,
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_columns = available_feature_columns(df)
    labels = _group_labels(df, group_column)
    descriptive_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for feature in feature_columns:
        values = pd.to_numeric(df[feature], errors="coerce")
        groups: list[tuple[str, np.ndarray]] = []
        for label, subset in df.groupby(labels, sort=True):
            group_values = finite_array(values.loc[subset.index])
            if len(group_values) < min_n:
                continue
            groups.append((str(label), group_values))
            summary = robust_summary(group_values, n_boot=n_boot, seed=seed)
            descriptive_rows.append(
                {
                    "grouping": group_column,
                    "group_label": str(label),
                    "feature": feature,
                    "feature_group": FEATURE_BY_NAME[feature].group,
                    **summary,
                }
            )
        if len(groups) < 2:
            continue
        effect = kruskal_effect([values for _, values in groups])
        ci_low, ci_high = (
            bootstrap_kruskal_epsilon(
                [values for _, values in groups],
                n_boot=n_boot,
                seed=seed,
            )
            if n_boot > 0
            else (math.nan, math.nan)
        )
        test_rows.append(
            {
                "grouping": group_column,
                "feature": feature,
                "feature_group": FEATURE_BY_NAME[feature].group,
                "n_groups": len(groups),
                **effect,
                "epsilon_ci_low": ci_low,
                "epsilon_ci_high": ci_high,
            }
        )

    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["q_value"] = benjamini_hochberg(tests["p_value"].to_numpy())
        tests["significant_fdr_0_05"] = tests["q_value"] < 0.05
        tests["effect_size"] = tests["epsilon_squared"].map(effect_size_label)
        tests = tests.sort_values(
            ["epsilon_squared", "p_value"], ascending=[False, True], na_position="last"
        ).reset_index(drop=True)

    descriptives = pd.DataFrame(descriptive_rows)
    return descriptives, tests


def section_comparison(
    df: pd.DataFrame,
    min_n: int = 3,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment E3: compare feature distributions across section labels."""

    return _group_comparison(df, "section", min_n, n_boot, seed)


def icc_one_way(groups: Sequence[Iterable[float]]) -> dict[str, float]:
    """One-way random-effects ICC(1) for clustered observations.

    ``groups`` are independent documents; observations inside a group are
    sections.  ICC is the share of total variance attributable to document
    identity.  It is clipped to [0, 1].
    """

    arrays = [finite_array(group) for group in groups]
    arrays = [array for array in arrays if len(array) > 0]
    k = len(arrays)
    n_total = int(sum(len(array) for array in arrays))
    result = {
        "n_documents": k,
        "n_samples": n_total,
        "mean_group_size": math.nan,
        "icc": math.nan,
        "between_sd": math.nan,
        "within_sd": math.nan,
    }
    if k < 2 or n_total <= k:
        return result

    sizes = np.asarray([len(array) for array in arrays], dtype=float)
    means = np.asarray([float(np.mean(array)) for array in arrays], dtype=float)
    grand_mean = float(np.concatenate(arrays).mean())
    ss_between = float(np.sum(sizes * (means - grand_mean) ** 2))
    ss_within = float(
        sum(float(np.sum((array - mean) ** 2)) for array, mean in zip(arrays, means, strict=False))
    )
    df_between = k - 1
    df_within = n_total - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    n_zero = (n_total - float(np.sum(sizes ** 2)) / n_total) / (k - 1)
    denominator = ms_between + (n_zero - 1.0) * ms_within
    icc = (ms_between - ms_within) / denominator if denominator > 0 else math.nan
    between_variance = (
        max(0.0, (ms_between - ms_within) / n_zero) if n_zero > 0 else math.nan
    )
    result.update(
        {
            "mean_group_size": float(np.mean(sizes)),
            "icc": float(min(1.0, max(0.0, icc))) if np.isfinite(icc) else math.nan,
            "between_sd": float(math.sqrt(between_variance))
            if np.isfinite(between_variance)
            else math.nan,
            "within_sd": float(math.sqrt(max(0.0, ms_within))),
        }
    )
    return result


def _bootstrap_icc(
    groups: list[np.ndarray], n_boot: int, seed: int
) -> tuple[float, float]:
    if len(groups) < 2 or n_boot <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_boot):
        sample = [groups[index] for index in rng.integers(0, len(groups), len(groups))]
        value = icc_one_way(sample)["icc"]
        if np.isfinite(value):
            estimates.append(float(value))
    if len(estimates) < 2:
        return math.nan, math.nan
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def document_variance_analysis(
    df: pd.DataFrame,
    min_sections: int = 2,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Experiment E2: between-document variance decomposition.

    For every feature, documents with at least ``min_sections`` finite values
    contribute one cluster.  ICC(1) is computed with a cluster bootstrap CI.
    """

    if "doc_id" not in df.columns:
        return pd.DataFrame()
    document_keys = document_key_series(df)
    rows: list[dict[str, Any]] = []
    for feature in available_feature_columns(df):
        values = pd.to_numeric(df[feature], errors="coerce")
        groups: list[np.ndarray] = []
        for _, subset in df.groupby(document_keys, sort=True):
            group_values = finite_array(values.loc[subset.index])
            if len(group_values) >= min_sections:
                groups.append(group_values)
        if len(groups) < 2:
            continue
        estimate = icc_one_way(groups)
        low, high = _bootstrap_icc(groups, n_boot=n_boot, seed=seed)
        icc = estimate["icc"]
        rows.append(
            {
                "feature": feature,
                "feature_group": FEATURE_BY_NAME[feature].group,
                **estimate,
                "icc_ci_low": low,
                "icc_ci_high": high,
                "between_document_heterogeneity": (
                    "high" if np.isfinite(icc) and icc >= 0.30
                    else "moderate" if np.isfinite(icc) and icc >= 0.10
                    else "low"
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("icc", ascending=False, na_position="last").reset_index(
        drop=True
    )


def document_comparison(
    df: pd.DataFrame,
    min_n: int = 2,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment E2: between-document variation on section-level samples."""

    working = df.copy()
    working["__document__"] = document_key_series(working)
    return _group_comparison(working, "__document__", min_n, n_boot, seed)


def length_sensitivity(
    df: pd.DataFrame,
    n_boot: int = 500,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Experiment E4: Spearman association between every feature and length."""

    if "word_count" not in df.columns:
        raise ValueError("Feature table has no word_count column.")
    length = pd.to_numeric(df["word_count"], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for feature in available_feature_columns(df):
        if feature == "word_count":
            continue
        values = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
        analysis = spearman_analysis(length, values, n_boot=n_boot, seed=seed)
        definition = FEATURE_BY_NAME[feature]
        rows.append(
            {
                "feature": feature,
                "feature_group": definition.group,
                "length_mechanical": definition.length_mechanical,
                "abs_rho": abs(analysis["spearman_rho"])
                if np.isfinite(analysis["spearman_rho"])
                else math.nan,
                **analysis,
                "length_sensitivity": sensitivity_label(
                    abs(analysis["spearman_rho"])
                    if np.isfinite(analysis["spearman_rho"])
                    else math.nan
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy())
    result["significant_fdr_0_05"] = result["q_value"] < 0.05
    return result.sort_values(
        "abs_rho", ascending=False, na_position="last"
    ).reset_index(drop=True)


def length_quartile_table(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Median feature values in word-count quartiles (length stratification)."""

    if "word_count" not in df.columns:
        raise ValueError("Feature table has no word_count column.")
    length = pd.to_numeric(df["word_count"], errors="coerce")
    valid = df.loc[length.notna()].copy()
    valid["word_count_numeric"] = length.loc[length.notna()]
    if len(valid) < 4:
        return pd.DataFrame()

    # Rank-based quartiles keep four bands even when many lengths are tied.
    valid["length_band"] = pd.qcut(
        valid["word_count_numeric"].rank(method="first"),
        q=4,
        labels=["Q1_shortest", "Q2", "Q3", "Q4_longest"],
    )
    features = (
        list(feature_columns)
        if feature_columns is not None
        else available_feature_columns(valid)
    )
    rows: list[dict[str, Any]] = []
    for band, subset in valid.groupby("length_band", observed=True, sort=True):
        for feature in features:
            values = pd.to_numeric(subset[feature], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            rows.append(
                {
                    "length_band": str(band),
                    "feature": feature,
                    "feature_group": FEATURE_BY_NAME[feature].group,
                    "n": len(values),
                    "median": float(np.median(values)),
                    "mean": float(np.mean(values)),
                    "word_count_min": float(subset["word_count_numeric"].min()),
                    "word_count_max": float(subset["word_count_numeric"].max()),
                }
            )
    return pd.DataFrame(rows)


def redundancy_analysis(
    df: pd.DataFrame,
    threshold: float = 0.9,
    min_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Experiment E5: Spearman correlation matrix and redundant clusters."""

    features = available_feature_columns(df)
    if len(features) < 2:
        empty = pd.DataFrame()
        return empty, empty, empty

    numeric = df[features].apply(pd.to_numeric, errors="coerce")
    correlation = numeric.corr(method="spearman", min_periods=min_n)

    pair_rows: list[dict[str, Any]] = []
    for i, left in enumerate(features):
        for right in features[i + 1 :]:
            rho = correlation.at[left, right]
            if not np.isfinite(rho) or abs(float(rho)) < threshold:
                continue
            pairwise = numeric[[left, right]].dropna()
            pair_rows.append(
                {
                    "feature_a": left,
                    "feature_b": right,
                    "group_a": FEATURE_BY_NAME[left].group,
                    "group_b": FEATURE_BY_NAME[right].group,
                    "spearman_rho": float(rho),
                    "abs_rho": abs(float(rho)),
                    "n": int(len(pairwise)),
                }
            )
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs = pairs.sort_values("abs_rho", ascending=False).reset_index(drop=True)

    # Union-find over features connected by a redundant pair.
    parent = {feature: feature for feature in features}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for row in pair_rows:
        union(row["feature_a"], row["feature_b"])

    clusters: dict[str, list[str]] = {}
    for feature in features:
        root = find(feature)
        clusters.setdefault(root, []).append(feature)

    cluster_rows: list[dict[str, Any]] = []
    cluster_index = 0
    for members in clusters.values():
        if len(members) < 2:
            continue
        cluster_index += 1
        scores: list[tuple[float, str]] = []
        for member in members:
            other_values = [
                abs(float(correlation.at[member, other]))
                for other in members
                if other != member and np.isfinite(correlation.at[member, other])
            ]
            scores.append(
                (
                    float(np.mean(other_values)) if other_values else math.nan,
                    member,
                )
            )
        finite_scores = [item for item in scores if np.isfinite(item[0])]
        representative = (
            min(finite_scores, key=lambda item: item[0])[1]
            if finite_scores
            else sorted(members)[0]
        )
        cluster_rhos = [
            abs(float(correlation.at[left, right]))
            for index, left in enumerate(members)
            for right in members[index + 1 :]
            if np.isfinite(correlation.at[left, right])
        ]
        cluster_rows.append(
            {
                "cluster_id": cluster_index,
                "size": len(members),
                "representative": representative,
                "members": "; ".join(members),
                "mean_abs_rho_to_members": (
                    float(np.mean(cluster_rhos)) if cluster_rhos else math.nan
                ),
                "max_abs_rho": float(np.max(cluster_rhos)) if cluster_rhos else math.nan,
            }
        )

    cluster_frame = pd.DataFrame(cluster_rows)
    if not cluster_frame.empty:
        cluster_frame = cluster_frame.sort_values(
            ["size", "max_abs_rho"], ascending=[False, False]
        ).reset_index(drop=True)
    return correlation, pairs, cluster_frame


def data_quality(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Coverage and missingness summary used by reports and the shortlist."""

    features = (
        list(feature_columns)
        if feature_columns is not None
        else available_feature_columns(df)
    )
    rows: list[dict[str, Any]] = []
    for feature in features:
        values = pd.to_numeric(df[feature], errors="coerce")
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "feature": feature,
                "feature_group": FEATURE_BY_NAME[feature].group,
                "n_present": int(len(finite)),
                "n_missing": int(len(df) - len(finite)),
                "missing_pct": float(1.0 - len(finite) / len(df)) if len(df) else math.nan,
                "n_unique": int(finite.nunique()),
                "min": float(finite.min()) if len(finite) else math.nan,
                "median": float(finite.median()) if len(finite) else math.nan,
                "max": float(finite.max()) if len(finite) else math.nan,
            }
        )
    per_feature = pd.DataFrame(rows)

    parser_features = [
        feature for feature in features if FEATURE_BY_NAME[feature].requires_parser
    ]
    parser_missing = bool(
        parser_features
        and all(
            pd.to_numeric(df[feature], errors="coerce").notna().sum() == 0
            for feature in parser_features
        )
    )
    summary: dict[str, Any] = {
        "n_samples": int(len(df)),
        "n_authors": int(df["author_id"].nunique()) if "author_id" in df else 0,
        "n_documents": int(document_key_series(df).nunique()) if "doc_id" in df else 0,
        "n_sections": int(df["section"].nunique()) if "section" in df else 0,
        "total_words": float(pd.to_numeric(df["word_count"], errors="coerce").sum())
        if "word_count" in df
        else math.nan,
        "median_sample_words": float(
            pd.to_numeric(df["word_count"], errors="coerce").median()
        )
        if "word_count" in df
        else math.nan,
        "n_features_expected": len(FEATURE_NAMES),
        "n_features_present": len(features),
        "parser_features_missing": parser_missing,
        "missing_cells_pct": float(per_feature["missing_pct"].mean())
        if len(per_feature)
        else math.nan,
    }
    return summary, per_feature


def build_feature_shortlist(
    quality: pd.DataFrame,
    length_table: pd.DataFrame,
    clusters: pd.DataFrame,
    max_missing: float = 0.20,
    max_abs_rho: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Heuristic shortlist of features with independent descriptive value.

    Exclusions are explicit and reported: excessive missingness, mechanical or
    high length sensitivity, and redundancy with a cluster representative.
    """

    length_lookup = {
        str(row["feature"]): row for _, row in length_table.iterrows()
    }
    redundant_with: dict[str, str] = {}
    if not clusters.empty:
        for _, row in clusters.iterrows():
            representative = str(row["representative"])
            for member in str(row["members"]).split(";"):
                member = member.strip()
                if member and member != representative:
                    redundant_with[member] = representative

    shortlist_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    for _, row in quality.iterrows():
        feature = str(row["feature"])
        reasons: list[str] = []
        if np.isfinite(row["missing_pct"]) and float(row["missing_pct"]) > max_missing:
            reasons.append(f"missing>{max_missing:.0%}")
        length_row = length_lookup.get(feature)
        mechanically_length_bound = FEATURE_BY_NAME[feature].length_mechanical
        if length_row is not None:
            mechanically_length_bound = bool(
                length_row.get("length_mechanical", mechanically_length_bound)
            )
            if not mechanically_length_bound and np.isfinite(
                length_row.get("abs_rho", math.nan)
            ) and float(length_row["abs_rho"]) >= max_abs_rho:
                reasons.append(f"|rho_length|>={max_abs_rho:.2f}")
        if mechanically_length_bound:
            reasons.append("mechanical length relation")
        if feature in redundant_with:
            reasons.append(f"redundant with {redundant_with[feature]}")

        record = {
            "feature": feature,
            "feature_group": row["feature_group"],
            "missing_pct": row["missing_pct"],
            "length_rho": (
                float(length_row["spearman_rho"])
                if length_row is not None
                and np.isfinite(length_row.get("spearman_rho", math.nan))
                else math.nan
            ),
        }
        if reasons:
            excluded_rows.append({**record, "reason": "; ".join(reasons)})
        else:
            shortlist_rows.append(record)

    return pd.DataFrame(shortlist_rows), pd.DataFrame(excluded_rows)

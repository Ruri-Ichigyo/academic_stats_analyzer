"""Markdown report rendering without extra table dependencies."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _format_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            return "NA"
        if numeric == 0.0:
            return "0"
        magnitude = abs(numeric)
        if magnitude >= 1e5 or magnitude < 1e-3:
            return f"{numeric:.3e}"
        return f"{numeric:.4g}"
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return text[:80] + "…" if len(text) > 80 else text


def md_table(
    frame: pd.DataFrame | None,
    columns: Iterable[str] | None = None,
    max_rows: int = 20,
    empty_message: str = "_No eligible data._",
) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""

    if frame is None or frame.empty:
        return empty_message
    selected = list(columns) if columns is not None else list(frame.columns)
    selected = [column for column in selected if column in frame.columns]
    if not selected:
        return empty_message

    lines = [
        "| " + " | ".join(selected) + " |",
        "| " + " | ".join("---" for _ in selected) + " |",
    ]
    for _, row in frame.head(max_rows).iterrows():
        lines.append(
            "| " + " | ".join(_format_value(row[column]) for column in selected) + " |"
        )
    if len(frame) > max_rows:
        lines.append(
            f"| _… {len(frame) - max_rows} more row(s); see the CSV output_ "
            + "| " * (len(selected) - 1)
            + "|"
        )
    return "\n".join(lines)


def _status_line(metadata: dict[str, Any]) -> str:
    quality = metadata.get("data_quality", {})
    return (
        f"Input: **{quality.get('n_samples', 'NA')}** samples, "
        f"**{quality.get('n_authors', 'NA')}** authors, "
        f"**{quality.get('n_documents', 'NA')}** documents, "
        f"**{quality.get('n_sections', 'NA')}** section labels, "
        f"**{quality.get('total_words', 0):.0f}** words."
        if isinstance(quality.get("total_words"), numbers.Real)
        else "Input summary unavailable."
    )


def write_report(
    path: str | Path,
    metadata: dict[str, Any],
    quality: dict[str, Any],
    quality_features: pd.DataFrame,
    e2_tests: pd.DataFrame,
    e2_variance: pd.DataFrame,
    e3_tests: pd.DataFrame,
    e4_length: pd.DataFrame,
    e5_pairs: pd.DataFrame,
    e5_clusters: pd.DataFrame,
    e6_stability: pd.DataFrame,
    shortlist: pd.DataFrame,
    excluded: pd.DataFrame,
) -> Path:
    """Write the human-readable experiment report."""

    path = Path(path)
    e1 = metadata.get("e1_reproducibility", {})
    warnings = metadata.get("warnings", [])
    counts = metadata.get("counts", {})

    lines: list[str] = [
        "# Academic Statistical Analyzer — v0.6 Experiment Report",
        "",
        f"Generated: `{metadata.get('created_utc', 'NA')}`  ",
        f"Package: `{metadata.get('package_version', 'NA')}`  ",
        f"Seed: `{metadata.get('parameters', {}).get('seed', 'NA')}`  ",
        f"Bootstrap resamples: `{metadata.get('parameters', {}).get('bootstrap_resamples', 'NA')}`",
        "",
        _status_line(metadata),
        "",
        "> This report is descriptive. It does **not** classify text as AI- or "
        "human-written, and no deviation should be read as an AI-origin probability.",
        "",
        "## 1. Data quality",
        "",
        f"- Features present: **{quality.get('n_features_present', 'NA')}** / "
        f"{quality.get('n_features_expected', 'NA')} registry features.",
        f"- Mean cell missingness: **{_format_value(quality.get('missing_cells_pct'))}**.",
        f"- Parser features missing entirely: **{_format_value(quality.get('parser_features_missing'))}**.",
        "",
    ]

    worst = quality_features.sort_values("missing_pct", ascending=False).head(10)
    lines += [
        md_table(
            worst,
            columns=["feature", "feature_group", "n_present", "missing_pct"],
            max_rows=10,
        ),
        "",
        "## 2. E1 — Feature extraction reproducibility",
        "",
    ]
    if e1.get("status") == "ok":
        lines += [
            f"- Documents compared twice: **{e1.get('n_documents_compared')}**.",
            f"- Feature values compared: **{e1.get('n_values_compared')}**.",
            f"- Exact match: **{_format_value(e1.get('exact_match'))}**; "
            f"mismatches: **{e1.get('n_mismatches')}**; "
            f"max abs diff: **{_format_value(e1.get('max_abs_diff'))}**.",
            f"- Extraction errors: **{len(e1.get('errors', []))}**.",
        ]
    else:
        lines.append(f"Skipped: {_format_value(e1.get('reason'))}.")
    lines += ["", "## 3. E2 — Between-document variation", ""]
    if e2_variance.empty and e2_tests.empty:
        lines.append(
            "_No eligible document groups. E2 needs at least two documents with "
            "two or more section samples each._"
        )
    else:
        lines.append(
            "ICC(1) is the share of feature variance attributable to document "
            "identity, treating sections as nested observations. Higher values "
            "mean documents differ more than sections within a document."
        )
        if not e2_variance.empty:
            lines += [
                "",
                md_table(
                    e2_variance,
                    columns=[
                        "feature", "feature_group", "n_documents", "n_samples",
                        "icc", "icc_ci_low", "icc_ci_high",
                        "between_document_heterogeneity",
                    ],
                    max_rows=15,
                ),
            ]
        if not e2_tests.empty:
            significant = int(e2_tests["significant_fdr_0_05"].sum())
            lines += [
                "",
                f"Exploratory Kruskal-Wallis by document: **{len(e2_tests)}** "
                f"features tested; FDR-significant: **{significant}**.",
                "",
                md_table(
                    e2_tests,
                    columns=[
                        "feature", "feature_group", "n_groups", "n_total",
                        "epsilon_squared", "q_value", "effect_size",
                    ],
                    max_rows=10,
                ),
            ]
    lines += ["", "## 4. E3 — Section differences", ""]
    if e3_tests.empty:
        lines.append(
            "_No eligible section comparison. E3 needs at least two sections "
            "with the minimum number of samples each._"
        )
    else:
        significant = int(e3_tests["significant_fdr_0_05"].sum())
        lines += [
            f"- Features tested: **{len(e3_tests)}**; FDR-significant: **{significant}**.",
            "- Sections from the same document are not independent; treat these "
            "q-values as exploratory.",
            "",
            md_table(
                e3_tests,
                columns=[
                    "feature", "feature_group", "n_groups", "n_total",
                    "epsilon_squared", "epsilon_ci_low", "epsilon_ci_high",
                    "q_value", "effect_size",
                ],
                max_rows=15,
            ),
        ]
    lines += ["", "## 5. E4 — Length sensitivity (priority experiment)", ""]
    if e4_length.empty:
        lines.append("_No length-sensitivity results._")
    else:
        high = int((e4_length["length_sensitivity"] == "high").sum())
        moderate = int((e4_length["length_sensitivity"] == "moderate").sum())
        lines += [
            f"- High sensitivity (|rho| >= 0.5): **{high}**; moderate "
            f"(0.3–0.5): **{moderate}**.",
            "- Features marked `yes` in `length_mechanical` are counts or "
            "otherwise mechanically tied to sample size.",
            "",
            md_table(
                e4_length,
                columns=[
                    "feature", "feature_group", "spearman_rho", "ci_low",
                    "ci_high", "q_value", "length_sensitivity",
                    "length_mechanical",
                ],
                max_rows=20,
            ),
        ]
    lines += ["", "## 6. E5 — Feature redundancy", ""]
    if e5_clusters.empty:
        lines.append("_No redundant clusters at the configured threshold._")
    else:
        lines += [
            f"- Redundant pairs at |rho| >= "
            f"{metadata.get('parameters', {}).get('redundancy_threshold', 'NA')}: "
            f"**{len(e5_pairs)}**; clusters: **{len(e5_clusters)}**.",
            "",
            md_table(
                e5_clusters,
                columns=[
                    "cluster_id", "size", "representative", "members",
                    "mean_abs_rho_to_members",
                ],
                max_rows=12,
            ),
        ]
    lines += ["", "## 7. E6 — Profile stability (leave-one-document-out)", ""]
    if e6_stability.empty:
        lines.append(
            "_No author had enough independent documents for a stability check._"
        )
    else:
        unstable = e6_stability.sort_values(
            "max_normalized_change", ascending=False
        ).head(15)
        lines += [
            f"- Author/feature rows evaluated: **{counts.get('e6_feature_author_rows', 'NA')}**.",
            f"- Stable at normalized change <= 0.25: "
            f"**{int(e6_stability['stable_0_25'].sum())}** / {len(e6_stability)}.",
            "",
            md_table(
                unstable,
                columns=[
                    "author_id", "feature", "feature_group", "n_documents",
                    "full_median", "max_normalized_change", "stable_0_25",
                ],
                max_rows=15,
            ),
        ]
    lines += ["", "## 8. Feature shortlist", ""]
    if shortlist.empty:
        lines.append("_No features survived the descriptive shortlist filters._")
    else:
        by_group = (
            shortlist.groupby("feature_group", sort=True)
            .size()
            .reset_index(name="n_features")
        )
        lines += [
            f"**{len(shortlist)}** features have no major missingness, no high "
            "mechanical length dependence, and are not redundant with a cluster "
            "representative. This is a heuristic subset, not a validated scale.",
            "",
            md_table(by_group, max_rows=10),
            "",
            md_table(
                shortlist,
                columns=["feature", "feature_group", "missing_pct", "length_rho"],
                max_rows=30,
            ),
        ]
        if not excluded.empty:
            lines += [
                "",
                f"Excluded features: **{len(excluded)}** (reasons are explicit in "
                "`excluded_features.csv`).",
                "",
                md_table(
                    excluded,
                    columns=["feature", "feature_group", "reason"],
                    max_rows=12,
                ),
            ]
    lines += [
        "",
        "## 9. Interpretation guardrails",
        "",
        "1. All statistics are descriptive; none is an authorship or AI-origin probability.",
        "2. Section-level samples from one document are not independent observations.",
        "3. Profile medians need enough independent documents; small samples should be reported with uncertainty.",
        "4. Length-sensitive features must be compared within matched length bands or adjusted.",
        "5. Multiple comparisons are controlled with Benjamini-Hochberg within each experiment family.",
        "6. PPL / language-model probability is intentionally absent from this stage.",
        "",
        "## 10. Warnings",
        "",
    ]
    if warnings:
        lines += [f"- {warning}" for warning in warnings]
    else:
        lines.append("- None.")
    lines += [
        "",
        "## 11. Output files",
        "",
    ]
    for name, filename in metadata.get("outputs", {}).items():
        label = name.replace("_", " ")
        lines.append(f"- `{filename}` — {label}")
    if metadata.get("plots"):
        lines.append("")
        lines.append("Plots: " + ", ".join(f"`plots/{v}`" for v in metadata["plots"].values()))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_profile_report(
    path: str | Path,
    metadata: dict[str, Any],
    summary: pd.DataFrame,
    deviations: pd.DataFrame,
    stability: pd.DataFrame | None = None,
    z_consistency: pd.DataFrame | None = None,
) -> Path:
    """Write a per-author descriptive profile report."""

    path = Path(path)
    lines: list[str] = [
        f"# Author Statistical Profile — `{metadata.get('author_id', 'NA')}`",
        "",
        f"- Samples: **{metadata.get('n_samples', 'NA')}**; "
        f"documents: **{metadata.get('n_documents', 'NA')}**; "
        f"features: **{metadata.get('n_features', 'NA')}**.",
        f"- Grouping: `{metadata.get('group_by', 'none')}`; bootstrap resamples: "
        f"**{metadata.get('bootstrap_resamples', 'NA')}**.",
        f"- Deviation baseline: `{metadata.get('deviation_mode', 'leave-one-document-out')}`.",
        "",
        "> Descriptive baseline only. Robust deviations are exploratory and are "
        "not evidence of authorship or AI origin.",
        "",
    ]
    if metadata.get("warning"):
        lines += [f"**Caution:** {metadata['warning']}", ""]

    lines += [
        "## Profile summary",
        "",
        md_table(
            summary,
            columns=[
                "scope", "feature", "feature_group", "n_values", "median",
                "ci_low", "ci_high", "iqr", "mad",
            ],
            max_rows=60,
        ),
        "",
        "## Largest sample deviations",
        "",
    ]
    if deviations.empty:
        lines.append("_No samples available._")
    else:
        top = deviations.sort_values(
            "max_abs_robust_z", ascending=False, na_position="last"
        ).head(15)
        preferred = [
            "doc_id", "document_id", "section", "profile_scope",
            "deviation_mode", "baseline_n_min", "self_inclusive_features",
            "max_abs_robust_z", "top_deviation_feature",
        ]
        columns = [column for column in preferred if column in top.columns]
        lines.append(md_table(top, columns=columns, max_rows=15))

    if stability is not None and not stability.empty:
        lines += [
            "",
            "## Stability (leave-one-document-out)",
            "",
            md_table(
                stability.sort_values("max_normalized_change", ascending=False),
                columns=[
                    "scope", "feature", "feature_group", "n_documents",
                    "full_median", "max_normalized_change", "stable_0_25",
                ],
                max_rows=20,
            ),
        ]
        if z_consistency is not None and not z_consistency.empty:
            lines += [
                "",
                "Self-inclusion inflation is the ratio of mean |z| using the full "
                "profile to mean |z| using the leave-one-out profile. Values above "
                "1 indicate that a sample helped define its own baseline.",
                "",
                md_table(
                    z_consistency.sort_values(
                        "self_inclusion_inflation", ascending=False
                    ),
                    columns=[
                        "scope", "feature", "n_pairs", "mean_abs_z_full",
                        "mean_abs_z_loo", "self_inclusion_inflation",
                    ],
                    max_rows=15,
                ),
            ]

    lines += [
        "",
        "## Guardrails",
        "",
        "1. A profile describes observed samples, not an author's true style distribution.",
        "2. Use section-specific profiles when possible; mixing sections can confound structure with style.",
        "3. With fewer than 10 independent documents, report medians and intervals descriptively.",
        "4. Robust z is a deviation measure, not a probability.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

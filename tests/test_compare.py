from __future__ import annotations

import math

import pandas as pd
import pytest

from academic_stats.compare import (
    build_feature_shortlist,
    data_quality,
    document_comparison,
    document_variance_analysis,
    icc_one_way,
    length_quartile_table,
    length_sensitivity,
    redundancy_analysis,
    section_comparison,
)


def _section_frame() -> pd.DataFrame:
    rows = []
    section_levels = {"introduction": 0, "methods": 1, "results": 2}
    for document_index in range(1, 6):
        for section, level in section_levels.items():
            rows.append(
                {
                    "doc_id": f"d{document_index}__{section}",
                    "document_id": f"d{document_index}",
                    "author_id": "a1",
                    "section": section,
                    "word_count": 100 + 10 * document_index + 5 * level,
                    "ttr": 0.40 + 0.10 * level + 0.01 * document_index,
                    "mattr_50": 0.40 + 0.10 * level + 0.01 * document_index,
                    "sentence_length_mean": 10.0 + 10.0 * level + 0.5 * document_index,
                    "function_word_ratio": 0.30
                    + 0.01 * ((document_index * 3 + level) % 4),
                }
            )
    return pd.DataFrame(rows)


def test_section_comparison_reports_q_values_and_effects():
    frame = _section_frame()
    descriptives, tests = section_comparison(frame, min_n=3, n_boot=10, seed=1)
    assert not descriptives.empty
    assert not tests.empty
    assert {"q_value", "epsilon_squared", "effect_size"}.issubset(tests.columns)
    assert tests["p_value"].min() < 0.05
    assert tests["epsilon_squared"].between(0, 1).all()
    assert tests["q_value"].between(0, 1).all()


def test_icc_one_way_detects_clustering():
    clustered = icc_one_way([[0, 0.1], [10, 10.1], [20, 20.1]])
    unclustered = icc_one_way([[0, 10], [0, 10], [0, 10]])
    assert clustered["icc"] > 0.99
    assert clustered["between_sd"] > clustered["within_sd"]
    assert unclustered["icc"] == pytest.approx(0.0)
    assert unclustered["between_sd"] == pytest.approx(0.0)


def test_document_variance_analysis_reports_icc_ci():
    frame = _section_frame()
    result = document_variance_analysis(frame, min_sections=2, n_boot=20, seed=1)
    assert not result.empty
    assert {"icc", "icc_ci_low", "icc_ci_high"}.issubset(result.columns)
    assert result["icc"].between(0, 1).all()
    assert result["n_documents"].eq(5).all()


def test_document_comparison_groups_by_document():
    frame = _section_frame()
    descriptives, tests = document_comparison(frame, min_n=2, n_boot=10, seed=1)
    assert set(descriptives["group_label"]) == {f"d{i}" for i in range(1, 6)}
    assert not tests.empty


def test_length_sensitivity_detects_monotonic_relation():
    frame = pd.DataFrame(
        {
            "doc_id": [f"d{i}" for i in range(20)],
            "document_id": [f"d{i}" for i in range(20)],
            "author_id": ["a"] * 20,
            "section": ["methods"] * 20,
            "word_count": [100 + 10 * i for i in range(20)],
            "ttr": [0.2 + 0.001 * (100 + 10 * i) for i in range(20)],
            "mattr_50": [0.5 - 0.001 * (100 + 10 * i) for i in range(20)],
            "sentence_length_mean": [15 + (i % 5) for i in range(20)],
        }
    )
    result = length_sensitivity(frame, n_boot=20, seed=2)
    indexed = result.set_index("feature")
    assert indexed.loc["ttr", "spearman_rho"] == pytest.approx(1.0)
    assert indexed.loc["ttr", "length_sensitivity"] == "high"
    assert indexed.loc["mattr_50", "spearman_rho"] == pytest.approx(-1.0)
    assert indexed.loc["sentence_length_mean", "length_sensitivity"] in {
        "low",
        "moderate",
        "high",
    }
    assert "q_value" in result.columns


def test_length_quartile_table_has_four_bands():
    frame = pd.DataFrame(
        {
            "doc_id": [f"d{i}" for i in range(20)],
            "author_id": ["a"] * 20,
            "section": ["methods"] * 20,
            "word_count": [100 + 10 * i for i in range(20)],
            "ttr": [0.5] * 20,
        }
    )
    table = length_quartile_table(frame)
    assert set(table["length_band"]) == {
        "Q1_shortest", "Q2", "Q3", "Q4_longest"
    }
    assert (table.groupby("length_band")["n"].first() == 5).all()


def test_redundancy_analysis_clusters_duplicates():
    frame = _section_frame()
    correlation, pairs, clusters = redundancy_analysis(
        frame, threshold=0.9, min_n=3
    )
    assert not correlation.empty
    assert any(
        {row.feature_a, row.feature_b} == {"ttr", "mattr_50"}
        for row in pairs.itertuples()
    )
    assert not clusters.empty
    ttr_cluster = clusters[
        clusters["members"].str.contains("ttr", regex=False)
    ].iloc[0]
    assert "mattr_50" in ttr_cluster["members"]


def test_data_quality_and_shortlist_reasons():
    frame = _section_frame()
    frame.loc[0, "ttr"] = math.nan
    summary, quality = data_quality(frame)
    assert summary["n_samples"] == 15
    assert summary["n_documents"] == 5
    ttr_row = quality[quality["feature"] == "ttr"].iloc[0]
    assert ttr_row["missing_pct"] == pytest.approx(1 / 15)

    length = length_sensitivity(frame, n_boot=0)
    _, _, clusters = redundancy_analysis(frame, threshold=0.9, min_n=3)
    shortlist, excluded = build_feature_shortlist(quality, length, clusters)
    excluded_features = set(excluded["feature"])
    assert "word_count" in excluded_features
    assert "mattr_50" in excluded_features
    assert not shortlist.empty
    assert "reason" in excluded.columns

from __future__ import annotations

import pandas as pd
import pytest

from academic_stats.profile import (
    ALL_SCOPE,
    build_profile,
    compute_deviations,
    lodo_stability,
)


def _profile_frame() -> pd.DataFrame:
    rows = []
    specs = [
        ("d1", 0.45, 14),
        ("d2", 0.50, 15),
        ("d3", 0.55, 30),
    ]
    for document, ttr, sentence_length in specs:
        for section in ["introduction", "methods"]:
            rows.append(
                {
                    "doc_id": f"{document}__{section}",
                    "document_id": document,
                    "author_id": "author_001",
                    "section": section,
                    "word_count": 100,
                    "ttr": ttr,
                    "mattr_50": ttr + 0.10,
                    "sentence_length_mean": sentence_length,
                }
            )
    return pd.DataFrame(rows)


def test_build_profile_scopes_and_metadata():
    frame = _profile_frame()
    summary, metadata = build_profile(
        frame,
        "author_001",
        group_by="section",
        min_group_n=2,
        n_boot=20,
    )
    assert set(summary["scope"]) == {ALL_SCOPE, "introduction", "methods"}
    assert metadata["n_documents"] == 3
    assert metadata["n_features"] == 4
    assert metadata["group_by"] == "section"
    pooled = summary[summary["scope"] == ALL_SCOPE]
    ttr_row = pooled[pooled["feature"] == "ttr"].iloc[0]
    assert ttr_row["median"] == pytest.approx(0.50)


def test_deviations_use_leave_one_document_out_baseline():
    frame = _profile_frame()
    summary, _ = build_profile(
        frame, "author_001", group_by="section", min_group_n=2, n_boot=20
    )
    deviations = compute_deviations(
        frame,
        summary,
        group_by="section",
        min_group_n=2,
        leave_one_document_out=True,
    )
    outlier = deviations.loc[deviations["document_id"] == "d3"].iloc[0]
    assert outlier["deviation_mode"] == "leave-one-document-out"
    assert outlier["profile_scope"] == "introduction"
    assert outlier["sentence_length_mean__robust_z"] > 3
    assert outlier["max_abs_robust_z"] > 3
    assert outlier["self_inclusive_features"] == 0
    assert outlier["baseline_n_min"] >= 2


def test_full_profile_deviations_are_labeled():
    frame = _profile_frame()
    summary, _ = build_profile(
        frame, "author_001", group_by=None, n_boot=20
    )
    deviations = compute_deviations(
        frame, summary, group_by=None, leave_one_document_out=False
    )
    assert set(deviations["deviation_mode"]) == {"full-profile"}
    assert set(deviations["profile_scope"]) == {ALL_SCOPE}


def test_lodo_stability_flags_unstable_feature():
    frame = pd.DataFrame(
        {
            "doc_id": ["d1", "d2", "d3"],
            "document_id": ["d1", "d2", "d3"],
            "author_id": ["a", "a", "a"],
            "section": ["body", "body", "body"],
            "word_count": [100, 100, 100],
            "ttr": [0.4, 0.5, 0.6],
            "sentence_length_mean": [10.0, 20.0, 100.0],
        }
    )
    stability, z_consistency = lodo_stability(frame, "a", group_by=None, min_values=2)
    assert len(stability) == 3
    by_feature = stability.set_index("feature")
    assert by_feature.loc["sentence_length_mean", "max_normalized_change"] > 2
    assert not bool(by_feature.loc["sentence_length_mean", "stable_0_25"])
    assert by_feature.loc["word_count", "max_normalized_change"] == 0
    assert bool(by_feature.loc["word_count", "stable_0_25"])
    assert "sentence_length_mean" in set(z_consistency["feature"])


def test_profile_rejects_unknown_author():
    frame = _profile_frame()
    with pytest.raises(ValueError, match="No rows"):
        build_profile(frame, "missing", n_boot=10)

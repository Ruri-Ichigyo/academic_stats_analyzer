from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from academic_stats.cli import main
from academic_stats.stylometry import (
    PROFILE_SCHEMA,
    build_stylometric_profile,
    compare_features,
    compare_manifest,
    compare_text,
    internal_consistency,
    load_stylometric_profile,
    profile_summary_frame,
    save_stylometric_profile,
    summarize_comparison,
)


def _stylometry_frame() -> pd.DataFrame:
    rows = []
    for document in range(1, 5):
        for section in ["introduction", "methods"]:
            rows.append(
                {
                    "doc_id": f"d{document}__{section}",
                    "document_id": f"d{document}",
                    "author_id": "author_001",
                    "section": section,
                    "word_count": 100 + 10 * document,
                    "ttr": 0.45 + 0.02 * document + (0.03 if section == "methods" else 0),
                    "mattr_50": 0.55 + 0.01 * document,
                    "sentence_length_mean": 14 + document + (2 if section == "methods" else 0),
                }
            )
    return pd.DataFrame(rows)


def test_profile_roundtrip_and_strict_json(tmp_path: Path):
    profile = build_stylometric_profile(
        _stylometry_frame(),
        "author_001",
        group_by="section",
        min_group_n=2,
        n_boot=20,
    )
    assert profile["schema"] == PROFILE_SCHEMA
    assert set(profile["scopes"]) >= {"__all__", "introduction", "methods"}
    assert "word_count" in profile["feature_names"]
    assert "word_count" not in profile["style_feature_names"]
    assert len(profile["scopes"]["__all__"]["baselines"]["ttr"]["quantiles"]) == 21
    assert len(profile["reference_distances"]) == 4

    path = tmp_path / "profile.json"
    save_stylometric_profile(profile, path)
    assert "NaN" not in path.read_text(encoding="utf-8")
    loaded = load_stylometric_profile(path)
    assert loaded["author_id"] == "author_001"
    assert loaded["schema"] == PROFILE_SCHEMA

    summary = profile_summary_frame(loaded)
    assert {"scope", "feature", "median", "ci_low", "ci_high"}.issubset(
        summary.columns
    )
    assert len(summary) == len(profile["scopes"]) * len(profile["feature_names"])


def test_compare_features_excludes_mechanical_length_from_distance():
    frame = _stylometry_frame()
    profile = build_stylometric_profile(
        frame, "author_001", group_by="section", min_group_n=2, n_boot=20
    )
    values = {
        feature: frame.loc[frame["document_id"] == "d4", feature].median()
        for feature in ["word_count", "ttr", "mattr_50", "sentence_length_mean"]
    }
    comparison = compare_features(
        values,
        profile,
        section="methods",
        min_group_n=2,
        target_id="target",
    )
    assert not comparison.empty
    assert comparison.loc[
        comparison["feature"] == "word_count", "length_mechanical"
    ].all()
    assert set(comparison["profile_scope"]) == {"methods"}
    assert comparison["robust_z"].notna().any()
    assert comparison["explanation"].str.contains("baseline median").all()

    summary = summarize_comparison(comparison, target_id="target")
    assert summary["n_features"] < summary["n_features_all"]
    assert summary["profile_distance"] == pytest.approx(summary["median_abs_z"])
    assert summary["top_feature"] != "word_count"
    assert summary["top_feature_all"] == "word_count"


def test_internal_consistency_flags_outlier_document():
    rows = []
    for document in range(1, 5):
        for section in ["introduction", "methods"]:
            outlier = document == 4
            rows.append(
                {
                    "doc_id": f"d{document}__{section}",
                    "document_id": f"d{document}",
                    "author_id": "a1",
                    "section": section,
                    "word_count": 100,
                    "ttr": 0.8 if outlier else 0.5,
                    "mattr_50": 0.8 if outlier else 0.55,
                    "sentence_length_mean": 40 if outlier else 15,
                }
            )
    frame = pd.DataFrame(rows)
    profile = build_stylometric_profile(
        frame, "a1", group_by="section", min_group_n=2, n_boot=20
    )
    distances, matrix, medians = internal_consistency(
        frame, profile, min_group_n=2
    )
    assert len(distances) == 4
    assert len(matrix) == 4
    assert (matrix.values.diagonal() == 0).all()
    assert matrix.equals(matrix.T)
    assert distances.iloc[0]["document_id"] == "d4"
    assert distances.iloc[0]["median_abs_z"] > distances.iloc[-1]["median_abs_z"]
    assert not medians.empty


def test_compare_text_and_manifest(tmp_path: Path, blank_nlp):
    frame = _stylometry_frame()
    profile = build_stylometric_profile(
        frame, "author_001", group_by="section", min_group_n=2, n_boot=20
    )
    text = (
        "The method uses a simple procedure and reports descriptive results. "
        "We collected samples and measured several outcomes carefully."
    )
    comparison, summary = compare_text(
        text,
        profile,
        blank_nlp,
        section="methods",
        min_group_n=2,
        target_id="new_text",
    )
    assert not comparison.empty
    assert summary["target_id"] == "new_text"
    assert summary["n_features"] > 0

    manifest = tmp_path / "manifest.csv"
    rows = []
    for index, section in enumerate(["introduction", "methods"], start=1):
        path = tmp_path / f"target_{index}.txt"
        path.write_text(text, encoding="utf-8")
        rows.append(
            {
                "doc_id": f"target_{index}",
                "text_path": path.name,
                "author_id": "author_001",
                "source": "personal",
                "domain": "general",
                "section": section,
                "license": "author_provided",
                "document_id": "target",
            }
        )
    pd.DataFrame(rows).to_csv(manifest, index=False)
    summaries, explanations, errors = compare_manifest(
        manifest, profile, blank_nlp, min_group_n=2
    )
    assert len(summaries) == 2
    assert not explanations.empty
    assert errors.empty


def test_stylometry_cli_end_to_end(tmp_path: Path, blank_nlp):
    frame = _stylometry_frame()
    features_path = tmp_path / "features.csv"
    frame.to_csv(features_path, index=False)
    target_path = tmp_path / "target.txt"
    target_path.write_text(
        "We used a simple method and report descriptive results.", encoding="utf-8"
    )
    output = tmp_path / "stylometry"
    code = main(
        [
            "stylometry",
            "--features",
            str(features_path),
            "--author-id",
            "author_001",
            "--output-dir",
            str(output),
            "--group-by",
            "section",
            "--min-group-n",
            "2",
            "--bootstrap",
            "20",
            "--text",
            str(target_path),
            "--section",
            "methods",
            "--spacy-model",
            "__missing_spacy_model__",
        ]
    )
    assert code == 0
    for filename in [
        "stylometry_profile.json",
        "stylometry_summary.csv",
        "document_distances.csv",
        "consistency_matrix.csv",
        "stylometry_report.md",
        "stylometry_report.html",
        "target_comparisons.csv",
        "target_feature_explanations.csv",
    ]:
        assert (output / filename).exists(), filename
    report = (output / "stylometry_report.md").read_text(encoding="utf-8")
    assert "Personal Stylometry Report" in report
    assert "Target checks" in report

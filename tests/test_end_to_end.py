from __future__ import annotations

from pathlib import Path

import pandas as pd

from academic_stats.corpus import parse_corpus
from academic_stats.data import read_text_file, resolve_text_path
from academic_stats.experiments import run_experiments
from academic_stats.features import extract_features
from academic_stats.profile import build_profile, compute_deviations


def test_example_corpus_runs_end_to_end(tmp_path: Path, blank_nlp):
    root = Path(__file__).resolve().parents[1]
    input_dir = root / "examples" / "corpus"
    processed = tmp_path / "processed"

    manifest, summary = parse_corpus(
        input_dir=input_dir,
        output_dir=processed,
        author_id="author_001",
        source="personal",
        domain="general",
        license_name="author_provided",
        min_words=20,
    )
    assert summary["n_documents"] == 3
    assert summary["n_samples"] == 18

    rows = []
    manifest_path = processed / "manifest.csv"
    for row in manifest.to_dict("records"):
        text = read_text_file(resolve_text_path(manifest_path, row["text_path"]))
        rows.append({**row, **extract_features(text, blank_nlp)})
    features = pd.DataFrame(rows)
    feature_path = tmp_path / "features.csv"
    features.to_csv(feature_path, index=False)

    output_dir = tmp_path / "experiments"
    metadata = run_experiments(
        features_path=feature_path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        n_boot=10,
        seed=3,
        min_section_n=3,
        min_document_n=2,
        e1_sample=5,
        skip_e1=False,
        make_plots=False,
    )

    assert metadata["e1_reproducibility"]["exact_match"] is True
    assert metadata["counts"]["n_rows"] == 18
    for filename in [
        "report.md",
        "experiment_metadata.json",
        "feature_dictionary.csv",
        "e3_section_tests.csv",
        "e4_length_sensitivity.csv",
        "e5_redundancy_clusters.csv",
        "e6_lodo_stability.csv",
    ]:
        assert (output_dir / filename).exists(), filename

    summary_frame, profile_metadata = build_profile(
        features,
        "author_001",
        group_by="section",
        min_group_n=3,
        n_boot=10,
    )
    assert profile_metadata["n_documents"] == 3
    assert not summary_frame.empty

    deviations = compute_deviations(
        features,
        summary_frame,
        group_by="section",
        min_group_n=3,
        leave_one_document_out=True,
    )
    assert set(deviations["deviation_mode"]) == {"leave-one-document-out"}
    assert deviations["max_abs_robust_z"].notna().sum() > 0

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from academic_stats.cli import main
from academic_stats.review import (
    compare_documents,
    compare_facts,
    record_revision,
    repeated_phrases,
    review_paper,
    segment_paper,
    within_paper_consistency,
)
from academic_stats.stylometry import build_stylometric_profile


def _profile_frame() -> pd.DataFrame:
    rows = []
    for document in range(1, 5):
        for section in ["introduction", "methods"]:
            rows.append(
                {
                    "doc_id": f"d{document}__{section}",
                    "document_id": f"d{document}",
                    "author_id": "author_001",
                    "section": section,
                    "word_count": 120 + 10 * document,
                    "ttr": 0.45 + 0.01 * document,
                    "mattr_50": 0.55 + 0.01 * document,
                    "sentence_length_mean": 14 + document,
                }
            )
    return pd.DataFrame(rows)


def _paper_text() -> str:
    long_sentence = (
        "Although the intervention was administered under controlled conditions, "
        "the observed response remained difficult to interpret because several "
        "unmeasured variables may have influenced the outcome in ways that the "
        "original design could not fully anticipate or quantify."
    )
    methods_sentence = (
        "Samples were collected, processed, and analysed according to the "
        "pre-specified protocol."
    )
    return f"""# Introduction

The study examines response variability in a controlled cohort. Prior work reported modest effects in similar populations [1]. We therefore measured the primary outcome at baseline and at twelve weeks in all participants who provided consent.

{long_sentence} This paragraph deliberately contains a much longer sentence than the author's usual introduction style, which makes the style difference easy to detect statistically while preserving a plausible scientific claim.

The same analytical approach was applied consistently across visits [2]. Numeric values such as 12 weeks and 45% response were recorded directly from the case report forms.

# Methods

{methods_sentence} The protocol was approved by the institutional review board, and all participants provided written informed consent before any study procedure began.

Repeated phrases can appear across sections when terminology is used consistently. The primary outcome was measured at baseline and at twelve weeks in every consenting participant. The primary outcome was measured at baseline and at twelve weeks again at the final visit.
"""


def test_segment_paper_is_section_aware():
    paragraphs = segment_paper(_paper_text(), preset="general", min_words=5)
    assert len(paragraphs) >= 5
    assert {paragraph.section for paragraph in paragraphs} == {
        "introduction",
        "methods",
    }
    assert paragraphs[0].paragraph_id == "S01P001"
    assert all(paragraph.word_count >= 5 for paragraph in paragraphs)


def test_review_paper_writes_outputs_and_suggestions(tmp_path: Path, parser_nlp):
    profile = build_stylometric_profile(
        _profile_frame(),
        "author_001",
        group_by="section",
        min_group_n=2,
        n_boot=20,
    )
    paper_path = tmp_path / "paper.md"
    paper_path.write_text(_paper_text(), encoding="utf-8")
    output_dir = tmp_path / "review"
    metadata = review_paper(
        paper_path=paper_path,
        output_dir=output_dir,
        profile=profile,
        min_words=5,
        max_suggestions=3,
    )
    assert metadata["schema"] == "academic-stats-review/v1"
    assert metadata["counts"]["n_paragraphs"] >= 5
    assert metadata["counts"]["n_words"] > 100
    assert metadata["profile_author"] == "author_001"
    for filename in [
        "paragraph_review.csv",
        "paragraph_feature_details.csv",
        "paper_consistency.csv",
        "repeated_phrases.csv",
        "suggestions.csv",
        "revision_log.jsonl",
        "review_report.md",
        "review_report.html",
        "review_metadata.json",
    ]:
        assert (output_dir / filename).exists(), filename

    review = pd.read_csv(output_dir / "paragraph_review.csv")
    assert {"paragraph_id", "section", "profile_distance", "reliability"}.issubset(
        review.columns
    )
    assert "text" not in review.columns
    suggestions = pd.read_csv(output_dir / "suggestions.csv")
    if not suggestions.empty:
        assert {
            "suggestion_id",
            "paragraph_id",
            "observation",
            "suggestion",
            "evidence",
            "priority",
        }.issubset(suggestions.columns)
        assert suggestions["suggestion"].str.contains(
            "Preserve numbers, citations, hedges, and claims"
        ).any()
    entries = [
        json.loads(line)
        for line in (output_dir / "revision_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(entries) == metadata["counts"]["n_suggestions"]
    assert all(entry["status"] == "proposed" for entry in entries)
    html_text = (output_dir / "review_report.html").read_text(encoding="utf-8")
    assert "Not a detector" in html_text
    assert "preserve" in html_text.lower()


def test_within_paper_consistency_and_repetition():
    paragraphs = segment_paper(_paper_text(), preset="general", min_words=5)
    rows = [
        {
            "paragraph_id": paragraph.paragraph_id,
            "section": paragraph.section,
            "word_count": paragraph.word_count,
            "sentence_length_mean": float(10 + index),
            "sentence_length_cv": 0.3,
            "ttr": 0.5,
            "mattr_50": 0.6,
            "comma_per_1k": 20.0,
            "semicolon_per_1k": 0.0,
            "passive_voice_ratio": 0.1,
            "mean_dependency_distance": 2.0,
        }
        for index, paragraph in enumerate(paragraphs)
    ]
    frame = pd.DataFrame(rows)
    frame.loc[frame.index[0], "sentence_length_mean"] = 100.0
    consistency, long_rows = within_paper_consistency(frame)
    assert "paper_consistency_flag" in consistency.columns
    assert not long_rows.empty
    assert consistency["paper_consistency_flag"].dtype == bool

    phrases = repeated_phrases(paragraphs)
    assert not phrases.empty
    assert phrases.iloc[0]["n_paragraphs"] >= 2
    assert phrases["phrase"].str.contains("baseline and at twelve").any()


def test_fact_preservation_is_conservative():
    original = (
        "We enrolled 120 patients between January 2020 and March 2021 [1]. "
        "Treatment may reduce symptoms by approximately 45% (Smith et al., 2020)."
    )
    identical = compare_facts(original, original)
    assert not identical["critical"] and not identical["warning"]

    changed_number = compare_facts(original, original.replace("120", "150"))
    assert changed_number["critical"]
    removed = changed_number["categories"]["numbers"]["removed"]
    added = changed_number["categories"]["numbers"]["added"]
    assert any("120" in item for item in removed)
    assert any("150" in item for item in added)

    changed_citation = compare_facts(original, original.replace("[1]", "[2]"))
    assert changed_citation["critical"]

    softened_hedge = compare_facts(
        original, original.replace("may reduce", "reduces")
    )
    assert softened_hedge["warning"]
    assert not softened_hedge["critical"]

    added_negation = compare_facts(
        original, original.replace("reduce symptoms", "not reduce symptoms")
    )
    assert added_negation["warning"]


def test_compare_documents_and_revision_log(tmp_path: Path):
    original_text = _paper_text()
    revised_text = original_text.replace(
        "Prior work reported modest effects", "Prior work reported small effects"
    ).replace("45% response", "50% response")
    result = compare_documents(original_text, revised_text)
    assert result["aligned_by_index"] is True
    assert result["critical"] is True
    assert result["document_diff"]["categories"]["numbers"]["removed"]

    log_path = tmp_path / "revision_log.jsonl"
    entry = record_revision(
        log_path=log_path,
        suggestion_id="SUG-0001",
        paragraph_id="S01P002",
        original_text="Prior work reported 120 effects.",
        revised_text="Prior work reported 150 effects.",
        note="test edit",
    )
    assert entry["status"] == "applied"
    assert entry["fact_check"]["critical"] is True
    assert entry["original_sha256"] != entry["revised_sha256"]
    saved = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert saved[0]["suggestion_id"] == "SUG-0001"
    assert saved[0]["note"] == "test edit"


def test_cli_review_verify_and_record(tmp_path: Path):
    paper_path = tmp_path / "paper.md"
    paper_path.write_text(_paper_text(), encoding="utf-8")
    review_dir = tmp_path / "review"
    code = main(
        [
            "review",
            "--paper",
            str(paper_path),
            "--output-dir",
            str(review_dir),
            "--min-words",
            "5",
        ]
    )
    assert code == 0
    assert (review_dir / "review_report.md").exists()

    revised_path = tmp_path / "revised.md"
    revised_path.write_text(
        _paper_text().replace("45% response", "50% response"),
        encoding="utf-8",
    )
    fact_dir = tmp_path / "fact"
    code = main(
        [
            "verify-revision",
            "--original",
            str(paper_path),
            "--revised",
            str(revised_path),
            "--output-dir",
            str(fact_dir),
        ]
    )
    assert code == 2
    assert (fact_dir / "fact_check.md").exists()
    assert json.loads((fact_dir / "fact_check.json").read_text())["critical"] is True

    log_path = tmp_path / "log.jsonl"
    code = main(
        [
            "review-record",
            "--log",
            str(log_path),
            "--suggestion-id",
            "SUG-0001",
            "--paragraph-id",
            "S01P001",
            "--original",
            str(paper_path),
            "--revised",
            str(revised_path),
            "--note",
            "applied wording edit",
        ]
    )
    assert code == 2
    assert log_path.exists()

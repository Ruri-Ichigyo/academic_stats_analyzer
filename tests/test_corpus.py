from __future__ import annotations

from pathlib import Path

from academic_stats.corpus import (
    aliases_for_preset,
    count_words,
    normalize_section,
    parse_corpus,
    parse_file,
)

FILLER = (
    "This section contains enough words for the parser to keep it in the "
    "sample corpus. "
)


def test_normalize_section_aliases():
    assert normalize_section("1. Introduction") == "introduction"
    assert normalize_section("Materials and Methods") == "methods"
    assert normalize_section("Related Work") == "related_work"
    assert normalize_section("3.2 Experimental Setup") == "methods"
    assert normalize_section("Custom Analysis") == "custom_analysis"


def test_markdown_sections_and_cleaning(tmp_path: Path):
    text = f"""# A Test Paper

## Abstract

{FILLER}{FILLER}

## Methods

{FILLER}We used **bold text**, a [project link](https://example.com/page), and more prose.

### Subsection heading

This subsection text belongs to the methods section and should remain in the sample. {FILLER}

| Condition | Value |
| --- | --- |
| A | 1 |
| B | 2 |

## References

1. A reference that should be excluded.
"""
    path = tmp_path / "paper.md"
    path.write_text(text, encoding="utf-8")
    sections, skipped = parse_file(path, min_words=10)

    assert [section.section for section in sections] == ["abstract", "methods"]
    methods = sections[1].text
    assert "**" not in methods
    assert "https://example.com" not in methods
    assert "project link" in methods
    assert "|" not in methods
    assert "Subsection heading" not in methods
    assert "This subsection text" in methods
    assert any(record["section"] == "references" for record in skipped)


def test_plain_text_heading_detection(tmp_path: Path):
    text = f"""Introduction

{FILLER}

Methods

{FILLER}

Results and Discussion

{FILLER}
"""
    path = tmp_path / "paper.txt"
    path.write_text(text, encoding="utf-8")
    sections, _ = parse_file(path, min_words=10)
    assert [section.section for section in sections] == [
        "introduction",
        "methods",
        "results_and_discussion",
    ]


def test_text_without_headings_becomes_body(tmp_path: Path):
    path = tmp_path / "paper.txt"
    path.write_text(FILLER * 3, encoding="utf-8")
    sections, _ = parse_file(path, min_words=10)
    assert len(sections) == 1
    assert sections[0].section == "body"


def test_min_words_filters_short_sections(tmp_path: Path):
    text = """## Abstract

Too short.

## Introduction

""" + FILLER * 2
    path = tmp_path / "paper.md"
    path.write_text(text, encoding="utf-8")
    sections, skipped = parse_file(path, min_words=20)
    assert [section.section for section in sections] == ["introduction"]
    assert any(record["section"] == "abstract" for record in skipped)


def test_parse_corpus_builds_manifest_and_files(tmp_path: Path):
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    (input_dir / "paper_one.md").write_text(
        f"# One\n\n## Abstract\n\n{FILLER * 2}\n\n## Methods\n\n{FILLER * 2}\n",
        encoding="utf-8",
    )
    (input_dir / "paper_two.txt").write_text(
        f"Introduction\n\n{FILLER * 2}\n\nMethods\n\n{FILLER * 2}\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "processed"

    manifest, summary = parse_corpus(
        input_dir=input_dir,
        output_dir=output_dir,
        author_id="author_001",
        source="personal",
        domain="general",
        license_name="author_provided",
        min_words=10,
    )

    assert summary["n_documents"] == 2
    assert summary["n_samples"] == 4
    assert manifest["doc_id"].is_unique
    for text_path in manifest["text_path"]:
        assert (output_dir / text_path).exists()
    assert (output_dir / "manifest.csv").exists()
    assert (output_dir / "parse_summary.json").exists()
    assert set(manifest["author_id"]) == {"author_001"}


def test_medical_preset_recognizes_clinical_headings(tmp_path: Path):
    text = f"""Patients and Methods

{FILLER * 2}

Strengths and Limitations

{FILLER * 2}
"""
    path = tmp_path / "clinical.txt"
    path.write_text(text, encoding="utf-8")
    sections, _ = parse_file(
        path,
        extra_section_map=aliases_for_preset("medical"),
        min_words=10,
    )
    assert [section.section for section in sections] == ["methods", "limitations"]


def test_section_map_does_not_rename_body(tmp_path: Path):
    path = tmp_path / "paper.txt"
    path.write_text(FILLER * 3, encoding="utf-8")
    sections, _ = parse_file(
        path,
        extra_section_map={"custom heading": "methods"},
        min_words=10,
    )
    assert sections[0].section == "body"


def test_count_words():
    assert count_words("one two three, 42 four") == 4

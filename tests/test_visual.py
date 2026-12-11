from __future__ import annotations

from pathlib import Path

import pandas as pd

from academic_stats.visual import build_visual_report


def _visual_frame() -> pd.DataFrame:
    rows = []
    for document_index in range(1, 6):
        for level, section in enumerate(["introduction", "methods", "results"]):
            rows.append(
                {
                    "doc_id": f"d{document_index}__{section}",
                    "document_id": f"d{document_index}",
                    "author_id": "a1",
                    "section": section,
                    "word_count": 100 + 10 * document_index + 5 * level,
                    "ttr": 0.40 + 0.10 * level + 0.01 * document_index,
                    "mattr_50": 0.42 + 0.09 * level + 0.01 * document_index,
                    "sentence_length_mean": 10.0 + 8.0 * level + 0.5 * document_index,
                    "function_word_ratio": 0.31 + 0.01 * ((document_index + level) % 3),
                }
            )
    return pd.DataFrame(rows)


def test_visual_report_is_self_contained(tmp_path: Path):
    frame = _visual_frame()
    features_path = tmp_path / "features.csv"
    frame.to_csv(features_path, index=False)

    ppl = frame[["doc_id", "section", "word_count"]].copy()
    ppl["ppl"] = [100 + index * 5 for index in range(len(ppl))]
    ppl_path = tmp_path / "ppl_samples.csv"
    ppl.to_csv(ppl_path, index=False)

    output = tmp_path / "visual_report.html"
    result = build_visual_report(
        features_path=features_path,
        output_path=output,
        ppl_path=ppl_path,
        title="Test Report",
    )
    assert result.exists()
    content = output.read_text(encoding="utf-8")
    assert "<img" in content
    assert "data:image/png;base64," in content
    assert "Test Report" in content
    assert "Length sensitivity" in content
    assert "Perplexity" in content
    assert "Descriptive only" in content
    assert content.count("<img") >= 4


def test_visual_report_handles_missing_optional_tables(tmp_path: Path):
    frame = _visual_frame()
    features_path = tmp_path / "features.csv"
    frame.to_csv(features_path, index=False)
    output = tmp_path / "visual_report.html"
    build_visual_report(features_path, output)
    content = output.read_text(encoding="utf-8")
    assert "No PPL table supplied" in content
    assert "Section medians" in content

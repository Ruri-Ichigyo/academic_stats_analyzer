from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

import academic_stats.ppl as ppl_module
from academic_stats.ppl import (
    PPLConfig,
    ScoreResult,
    analyze_manifest,
    ppl_from_sum,
    window_slices,
)


def test_ppl_from_sum_known_values():
    result = ppl_from_sum(-10.0, 10)
    assert result["ppl"] == pytest.approx(math.e)
    assert result["mean_logprob"] == pytest.approx(-1.0)
    assert result["bits_per_token"] == pytest.approx(1.0 / math.log(2.0))
    invalid = ppl_from_sum(math.nan, 0)
    assert math.isnan(invalid["ppl"])
    assert invalid["n_scored_tokens"] == 0


def test_window_slices_cover_each_token_once():
    for n_tokens in (2, 3, 10, 25):
        for window in (2, 4, 8):
            for stride in range(1, window):
                slices = window_slices(n_tokens, window, stride)
                covered: list[int] = []
                for window_start, window_end, score_start, score_end in slices:
                    assert window_start <= score_start <= score_end <= window_end
                    covered.extend(range(score_start, score_end))
                assert covered == list(range(1, n_tokens))


def test_window_slices_reject_invalid_parameters():
    with pytest.raises(ValueError):
        window_slices(10, 1, 1)
    with pytest.raises(ValueError):
        window_slices(10, 4, 4)
    with pytest.raises(ValueError):
        window_slices(10, 4, 0)


def test_analyze_manifest_aggregates_with_fake_scorer(tmp_path: Path, monkeypatch):
    manifest = tmp_path / "manifest.csv"
    rows = []
    for section in ["abstract", "introduction"]:
        text_path = tmp_path / f"{section}.txt"
        text_path.write_text("A short sample sentence.", encoding="utf-8")
        rows.append(
            {
                "doc_id": f"doc__{section}",
                "text_path": text_path.name,
                "author_id": "author_001",
                "source": "personal",
                "domain": "general",
                "section": section,
                "license": "author_provided",
                "document_id": "doc",
            }
        )
    pd.DataFrame(rows).to_csv(manifest, index=False)

    class FakeScorer:
        metadata = {"backend": "fake", "model": "fake"}

        def score(self, text: str) -> ScoreResult:
            return ScoreResult(
                n_tokens=10,
                n_scored_tokens=9,
                sum_logprob=-9.0,
                mean_logprob=-1.0,
                ppl=math.e,
                bits_per_token=1.0 / math.log(2.0),
            )

    monkeypatch.setattr(
        ppl_module, "HuggingFaceScorer", lambda config: FakeScorer()
    )
    output = tmp_path / "ppl"
    metadata = analyze_manifest(manifest, output, PPLConfig(), limit=0)

    assert metadata["counts"]["n_samples"] == 2
    assert metadata["counts"]["n_documents"] == 1
    assert metadata["counts"]["n_sections"] == 2
    assert metadata["overall"]["ppl"] == pytest.approx(math.e)
    samples = pd.read_csv(output / "ppl_samples.csv")
    assert samples["n_scored_tokens"].sum() == 18
    assert (output / "ppl_documents.csv").exists()
    assert (output / "ppl_sections.csv").exists()
    assert (output / "ppl_metadata.json").exists()

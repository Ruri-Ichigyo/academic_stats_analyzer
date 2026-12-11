from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from academic_stats.benchmark import (
    normalize_label,
    prepare_benchmark,
    synth_benchmark,
)
from academic_stats.benchmark_eval import (
    classification_metrics,
    roc_auc,
    run_benchmark,
)
from academic_stats.data import (
    DataValidationError,
    read_text_file,
    resolve_text_path,
)
from academic_stats.features import extract_features


def test_normalize_label_common_values():
    assert normalize_label("Human") == "human"
    assert normalize_label("human-written") == "human"
    assert normalize_label("machine") == "ai"
    assert normalize_label(0) == "human"
    assert normalize_label(1) == "ai"
    assert normalize_label("yes", {"yes": "ai"}) == "ai"
    with pytest.raises(DataValidationError):
        normalize_label("maybe")


def test_roc_auc_and_metrics_known_values():
    y = [0, 0, 1, 1]
    assert roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc(y, [0.8, 0.9, 0.1, 0.2]) == pytest.approx(0.0)
    assert roc_auc(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    metrics = classification_metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["f1_ai"] == pytest.approx(1.0)


def test_prepare_benchmark_csv(tmp_path: Path):
    input_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        [
            {
                "id": "h1",
                "text": "This is a human written methods section with enough words to keep it.",
                "label": "human",
                "domain": "medicine",
            },
            {
                "id": "a1",
                "text": "This is a generated methods section with enough words to keep it.",
                "label": "machine",
                "domain": "medicine",
            },
        ]
    ).to_csv(input_path, index=False)
    output = tmp_path / "benchmark"
    manifest, metadata = prepare_benchmark(
        input_path, output, preset_name="generic", min_words=5
    )
    assert len(manifest) == 2
    assert set(manifest["label"]) == {"human", "ai"}
    assert set(manifest["label_binary"]) == {0, 1}
    assert all((output / path).exists() for path in manifest["text_path"])
    assert metadata["counts"]["n_samples"] == 2
    assert (output / "benchmark_manifest.csv").exists()


def test_prepare_benchmark_column_map_and_label_map(tmp_path: Path):
    input_path = tmp_path / "custom.jsonl"
    pd.DataFrame(
        [
            {"uid": "h1", "content": "A human sample with enough words for the adapter.", "target": "real"},
            {"uid": "a1", "content": "A generated sample with enough words for the adapter.", "target": "fake"},
        ]
    ).to_json(input_path, orient="records", lines=True)
    output = tmp_path / "benchmark_custom"
    manifest, _ = prepare_benchmark(
        input_path,
        output,
        column_map={"id": "uid", "text": "content", "label": "target"},
        label_map={"real": "human", "fake": "ai"},
        min_words=5,
    )
    assert set(manifest["label"]) == {"human", "ai"}


def test_prepare_raid_preset_derives_label_from_model(tmp_path: Path):
    input_path = tmp_path / "raid.csv"
    pd.DataFrame(
        [
            {
                "id": "h1",
                "source_id": "s1",
                "model": "human",
                "decoding": "none",
                "attack": "none",
                "domain": "abstracts",
                "generation": "A human abstract with enough words to pass the adapter filter.",
            },
            {
                "id": "a1",
                "source_id": "s1",
                "model": "gpt4",
                "decoding": "greedy",
                "attack": "none",
                "domain": "abstracts",
                "generation": "A generated abstract with enough words to pass the adapter filter.",
            },
        ]
    ).to_csv(input_path, index=False)
    output = tmp_path / "raid"
    manifest, metadata = prepare_benchmark(
        input_path, output, preset_name="raid", min_words=5
    )
    assert set(manifest["label"]) == {"human", "ai"}
    assert manifest["document_id"].nunique() == 1
    assert set(manifest["model"]) == {"human", "gpt4"}
    assert metadata["preset"] == "raid"


def test_prepare_medaid_json_multilingual(tmp_path: Path):
    import json

    input_path = tmp_path / "medaid.json"
    records = [
        {
            "hash": "h1",
            "text": "A human biomedical text with enough words for the adapter.",
            "target": 0,
            "source": "HUMAN",
            "language": "en",
            "ratio": None,
        },
        {
            "hash": "a1",
            "text": "A generated biomedical text with enough words for the adapter.",
            "target": 1,
            "source": "gpt4o",
            "language": "es",
            "ratio": "0.5",
        },
    ]
    input_path.write_text(json.dumps(records), encoding="utf-8")
    output = tmp_path / "medaid"
    manifest, _ = prepare_benchmark(
        input_path, output, preset_name="medaid_ml", min_words=5
    )
    assert set(manifest["label"]) == {"human", "ai"}
    assert set(manifest["model"]) == {"HUMAN", "gpt4o"}
    assert set(manifest["language"]) == {"en", "es"}
    assert set(manifest["document_id"]) == {"h1", "a1"}


def test_synthetic_benchmark_and_evaluation(tmp_path: Path, blank_nlp):
    corpus, metadata = synth_benchmark(
        tmp_path / "synthetic", n_human=8, n_ai=8, seed=7
    )
    assert metadata["counts"]["n_samples"] == 32
    rows = []
    manifest_path = tmp_path / "synthetic" / "benchmark_manifest.csv"
    for row in corpus.to_dict("records"):
        text = read_text_file(resolve_text_path(manifest_path, row["text_path"]))
        rows.append({**row, **extract_features(text, blank_nlp)})
    features = pd.DataFrame(rows)
    feature_path = tmp_path / "features.csv"
    features.to_csv(feature_path, index=False)

    output = tmp_path / "results"
    result = run_benchmark(
        feature_path,
        output,
        n_splits=3,
        n_boot=10,
        seed=7,
    )
    assert result["counts"]["n_samples"] == 32
    assert result["counts"]["n_human"] == 16
    assert result["counts"]["n_ai"] == 16
    metrics = pd.read_csv(output / "benchmark_model_metrics.csv")
    assert set(metrics["model"]) == {"logistic", "univariate"}
    assert metrics["auc"].max() > 0.6
    assert (output / "benchmark_report.md").exists()
    assert (output / "benchmark_report.html").exists()
    assert (output / "benchmark_ablation.csv").exists()
    assert any("Synthetic" in warning for warning in result["warnings"])

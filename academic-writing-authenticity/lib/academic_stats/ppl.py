"""Language-model probability analysis (perplexity) with a fixed causal LM.

PPL is a model-relative measurement.  It is **not** comparable across models,
tokenizers, context windows, or scoring rules, and it is not an AI-origin
probability.  Every run records the exact model, revision, tokenizer, device,
window, and stride used.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .data import (
    DataValidationError,
    document_key_series,
    load_manifest,
    read_text_file,
    resolve_text_path,
    sha256_file,
)
from .stats import spearman_analysis

_NATURAL_LOG_2 = math.log(2.0)


@dataclass(frozen=True)
class PPLConfig:
    model: str = "distilgpt2"
    revision: str | None = None
    device: str = "cpu"
    window: int = 1024
    stride: int = 512
    add_bos: bool = False
    local_files_only: bool = False
    trust_remote_code: bool = False


@dataclass(frozen=True)
class ScoreResult:
    n_tokens: int
    n_scored_tokens: int
    sum_logprob: float
    mean_logprob: float
    ppl: float
    bits_per_token: float


def ppl_from_sum(sum_logprob: float, n_tokens: int) -> dict[str, float]:
    """Convert summed natural-log probabilities into PPL and bits/token."""

    if n_tokens <= 0 or not math.isfinite(sum_logprob):
        return {
            "n_scored_tokens": int(max(0, n_tokens)),
            "mean_logprob": math.nan,
            "ppl": math.nan,
            "bits_per_token": math.nan,
        }
    mean_logprob = float(sum_logprob) / n_tokens
    return {
        "n_scored_tokens": int(n_tokens),
        "mean_logprob": mean_logprob,
        "ppl": float(math.exp(-mean_logprob)),
        "bits_per_token": float(-mean_logprob / _NATURAL_LOG_2),
    }


def window_slices(
    n_tokens: int, window: int, stride: int
) -> list[tuple[int, int, int, int]]:
    """Return ``(window_start, window_end, score_start, score_end)`` slices.

    The first token of a sequence has no left context and is never scored.  For
    later windows, only tokens beyond the previous window are scored, so every
    token contributes exactly once.  ``stride`` must be smaller than ``window``
    to guarantee sufficient left context for each newly scored token.
    """

    if window < 2:
        raise ValueError("window must be >= 2")
    if stride < 1 or stride >= window:
        raise ValueError("stride must satisfy 1 <= stride < window")
    if n_tokens <= 1:
        return []

    slices: list[tuple[int, int, int, int]] = []
    start = 0
    score_from = 1
    while start < n_tokens:
        end = min(start + window, n_tokens)
        score_start = max(score_from, start)
        if score_start < end:
            slices.append((start, end, score_start, end))
        if end >= n_tokens:
            break
        score_from = end
        start += stride
    return slices


class HuggingFaceScorer:
    """Causal-LM scorer backed by ``transformers`` and ``torch``.

    The model is loaded once and reused for every document.  Text is tokenised
    without truncation; long documents are scored with overlapping windows.
    """

    def __init__(self, config: PPLConfig):
        self.config = config
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # optional dependency
            raise RuntimeError(
                "PPL requires optional dependencies. Install with "
                "'pip install -e \".[ppl]\"' or "
                "'pip install torch transformers'."
            ) from exc

        self._torch = torch
        device = config.device
        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,
            revision=config.revision,
            local_files_only=config.local_files_only,
            trust_remote_code=config.trust_remote_code,
        )
        model_kwargs: dict[str, Any] = {
            "revision": config.revision,
            "local_files_only": config.local_files_only,
            "trust_remote_code": config.trust_remote_code,
        }
        # transformers 5 renamed torch_dtype to dtype.
        dtype_key = (
            "dtype"
            if int(transformers.__version__.split(".")[0]) >= 5
            else "torch_dtype"
        )
        model_kwargs[dtype_key] = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model, **model_kwargs
        )
        if getattr(self.model.config, "is_encoder_decoder", False):
            raise DataValidationError(
                "PPL scoring requires a causal (decoder-only) language model."
            )
        self.model.eval()
        self.model.to(device)

        max_context = getattr(
            self.model.config,
            "max_position_embeddings",
            getattr(self.model.config, "n_positions", config.window),
        )
        self.max_context = int(max_context) if max_context else int(config.window)
        self.window = max(2, min(int(config.window), self.max_context))
        self.stride = int(config.stride)
        if self.stride >= self.window:
            self.stride = max(1, self.window // 2)
        resolved_revision = getattr(self.model.config, "_commit_hash", None)
        if not resolved_revision:
            resolved_revision = getattr(self.tokenizer, "init_kwargs", {}).get(
                "_commit_hash"
            )
        self.metadata: dict[str, Any] = {
            "backend": "huggingface_causal_lm",
            "model": config.model,
            "revision": config.revision or "default",
            "revision_resolved": resolved_revision or "unknown",
            "tokenizer_class": type(self.tokenizer).__name__,
            "model_class": type(self.model).__name__,
            "device": device,
            "torch_dtype": "float32",
            "transformers_version": transformers.__version__,
            "window": self.window,
            "stride": self.stride,
            "add_bos": bool(config.add_bos),
            "requested_window": int(config.window),
            "model_max_context": self.max_context,
            "n_parameters": int(sum(p.numel() for p in self.model.parameters())),
            "local_files_only": bool(config.local_files_only),
            "trust_remote_code": bool(config.trust_remote_code),
        }

    def score(self, text: str) -> ScoreResult:
        torch = self._torch
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=False,
        )
        ids = encoded["input_ids"][0]
        if self.config.add_bos and self.tokenizer.bos_token_id is not None:
            bos = torch.tensor(
                [self.tokenizer.bos_token_id], dtype=ids.dtype, device=ids.device
            )
            ids = torch.cat([bos, ids])

        n_tokens = int(ids.numel())
        if n_tokens <= 1:
            metrics = ppl_from_sum(math.nan, 0)
            return ScoreResult(
                n_tokens=n_tokens,
                n_scored_tokens=0,
                sum_logprob=math.nan,
                mean_logprob=math.nan,
                ppl=math.nan,
                bits_per_token=math.nan,
            )

        slices = window_slices(n_tokens, self.window, self.stride)
        total_logprob = 0.0
        total_scored = 0
        for window_start, window_end, score_start, score_end in slices:
            window_ids = ids[window_start:window_end].unsqueeze(0).to(self.device)
            attention_mask = torch.ones_like(window_ids)
            with torch.inference_mode():
                logits = self.model(
                    input_ids=window_ids, attention_mask=attention_mask
                ).logits
            # logits[:, :-1] predict tokens [1:]
            log_probs = torch.log_softmax(logits.float()[:, :-1, :], dim=-1)
            targets = window_ids[:, 1:]
            token_logprobs = (
                log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
            )
            global_indices = torch.arange(
                window_start + 1,
                window_end,
                device=token_logprobs.device,
            )
            mask = (global_indices >= score_start) & (global_indices < score_end)
            selected = token_logprobs[mask]
            total_logprob += float(selected.sum().item())
            total_scored += int(selected.numel())

        metrics = ppl_from_sum(total_logprob, total_scored)
        return ScoreResult(
            n_tokens=n_tokens,
            n_scored_tokens=int(metrics["n_scored_tokens"]),
            sum_logprob=float(total_logprob),
            mean_logprob=float(metrics["mean_logprob"]),
            ppl=float(metrics["ppl"]),
            bits_per_token=float(metrics["bits_per_token"]),
        )


def _module_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _aggregate(frame: pd.DataFrame, grouping: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for value, subset in frame.groupby(grouping, sort=True):
        total_logprob = float(subset["sum_logprob"].sum())
        scored = int(subset["n_scored_tokens"].sum())
        metrics = ppl_from_sum(total_logprob, scored)
        rows.append(
            {
                grouping: str(value),
                "n_samples": int(len(subset)),
                "n_tokens": int(subset["n_tokens"].sum()),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def analyze_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    config: PPLConfig,
    limit: int = 0,
) -> dict[str, Any]:
    """Score every manifest row and write sample/document/section PPL tables."""

    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    if limit:
        manifest = manifest.head(limit)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    scorer = HuggingFaceScorer(config)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for row in manifest.to_dict("records"):
        try:
            text = read_text_file(
                resolve_text_path(manifest_path, row["text_path"])
            )
            result = scorer.score(text)
            rows.append(
                {
                    **row,
                    "n_tokens": result.n_tokens,
                    "n_scored_tokens": result.n_scored_tokens,
                    "sum_logprob": result.sum_logprob,
                    "mean_logprob": result.mean_logprob,
                    "ppl": result.ppl,
                    "bits_per_token": result.bits_per_token,
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "doc_id": str(row.get("doc_id", "")),
                    "text_path": str(row.get("text_path", "")),
                    "error": str(exc),
                }
            )

    samples = pd.DataFrame(rows)
    if samples.empty:
        if errors:
            pd.DataFrame(errors).to_csv(
                output_path / "ppl_errors.csv", index=False
            )
        raise DataValidationError(
            "PPL scoring produced no usable samples. See ppl_errors.csv."
        )
    samples.to_csv(output_path / "ppl_samples.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(output_path / "ppl_errors.csv", index=False)

    document_keys = document_key_series(samples)
    samples["__document__"] = document_keys
    documents = _aggregate(samples, "__document__").rename(
        columns={"__document__": "document_id"}
    )
    documents.to_csv(output_path / "ppl_documents.csv", index=False)

    sections = _aggregate(samples, "section") if "section" in samples.columns else pd.DataFrame()
    if not sections.empty:
        sections.to_csv(output_path / "ppl_sections.csv", index=False)

    overall = ppl_from_sum(
        float(samples["sum_logprob"].sum()),
        int(samples["n_scored_tokens"].sum()),
    )
    length_relationship = spearman_analysis(
        samples["n_tokens"], samples["ppl"], n_boot=0
    )
    metadata: dict[str, Any] = {
        "schema": "academic-stats-ppl/v0.5",
        "created_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {
            "torch": _module_version("torch"),
            "transformers": _module_version("transformers"),
        },
        "config": asdict(config),
        "scorer": scorer.metadata,
        "input": {
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "n_rows_requested": int(len(manifest)),
        },
        "counts": {
            "n_samples": int(len(samples)),
            "n_errors": int(len(errors)),
            "n_documents": int(len(documents)),
            "n_sections": int(len(sections)),
        },
        "overall": overall,
        "length_relationship": {
            "spearman_rho_ppl_vs_tokens": length_relationship["spearman_rho"],
            "p_value": length_relationship["p_value"],
            "n": length_relationship["n"],
        },
        "interpretation": (
            "PPL is model-relative and lower means the model finds the text more "
            "predictable. It is not an AI-origin probability and is not comparable "
            "across models, tokenizers, windows, or strides."
        ),
    }
    (output_path / "ppl_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return metadata

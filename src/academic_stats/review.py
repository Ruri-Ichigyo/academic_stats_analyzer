"""Paragraph-level academic writing review and revision verification.

The engine is deliberately conservative:

- it compares each paragraph with a section-aware author profile;
- it proposes clarity/consistency edits, never detector evasion;
- it records proposals in a JSONL revision log;
- it verifies that numbers, citations, abbreviations, and hedges survive edits.

It never rewrites a paper on its own.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .corpus import aliases_for_preset, clean_section_text, count_words, split_sections
from .data import DataValidationError, load_features, read_text_file
from .features import extract_features, load_nlp
from .report import md_table
from .stylometry import (
    build_stylometric_profile,
    compare_features,
    summarize_comparison,
)

REVIEW_SCHEMA = "academic-stats-review/v1"
DEFAULT_MIN_WORDS = 10
DEFAULT_MAX_SUGGESTIONS = 2
KEY_METRICS: tuple[str, ...] = (
    "word_count",
    "sentence_count",
    "sentence_length_mean",
    "sentence_length_cv",
    "ttr",
    "mattr_50",
    "mtld",
    "hdd_42",
    "function_word_ratio",
    "comma_per_1k",
    "semicolon_per_1k",
    "passive_voice_ratio",
    "mean_dependency_distance",
    "mean_dependency_depth",
)

_NUMBER_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:%|mg|g|kg|ml|L|mm|cm|m|years?|months?|weeks?|days?|hours?|patients?|participants?)?\b"
)
_CITATION_RES = (
    re.compile(r"\[[0-9]+(?:[-,–][0-9]+)*\]"),
    re.compile(r"\([A-Z][A-Za-z-]+(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?\)"),
    re.compile(r"\b[A-Z][A-Za-z-]+\s+et\s+al\.\s*\(?\d{4}\)?"),
)
_ABBREVIATION_RE = re.compile(r"\b[A-Z]{2,}\b")
_HEDGES = frozenset(
    {
        "may", "might", "could", "possibly", "likely", "suggest", "suggests",
        "appear", "appears", "seem", "seems", "potential", "potentially",
        "probably", "perhaps", "approximately", "about", "tend", "tends",
    }
)
_NEGATIONS = frozenset(
    {"not", "no", "never", "none", "neither", "nor", "without", "cannot", "n't"}
)
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with",
        "by", "as", "at", "from", "that", "this", "these", "those", "is", "are",
        "was", "were", "be", "been", "being", "we", "our", "it", "its", "their",
        "they", "them", "has", "have", "had", "do", "does", "did", "which",
        "who", "whom", "whose", "can", "could", "may", "might", "will", "would",
        "should", "than", "then", "there", "here", "also", "such", "into", "not",
    }
)

_FEATURE_CATEGORY: dict[str, str] = {
    "sentence_length_cv": "clarity",
    "sentence_length_mean": "clarity",
    "sentence_length_sd": "clarity",
    "ttr": "consistency",
    "mattr_50": "consistency",
    "mtld": "consistency",
    "hdd_42": "consistency",
    "passive_voice_ratio": "clarity",
    "mean_dependency_distance": "clarity",
    "mean_dependency_depth": "clarity",
    "max_dependency_depth": "clarity",
    "comma_per_1k": "clarity",
    "semicolon_per_1k": "clarity",
    "flesch_reading_ease": "readability",
    "flesch_kincaid_grade": "readability",
    "gunning_fog": "readability",
}


def _suggest_for_feature(feature: str, z_value: float) -> str | None:
    """Return direction-aware advice, or None when the deviation is benign."""

    higher = z_value > 0
    if feature in {"sentence_length_cv", "sentence_length_sd"}:
        if higher:
            return (
                "Sentence lengths vary more than the baseline. Check whether the "
                "variation is intentional; do not flatten it mechanically."
            )
        return (
            "Sentence lengths are more uniform than the baseline. Consider "
            "varying sentence length only where it improves clarity; do not "
            "change technical claims."
        )
    if feature == "sentence_length_mean":
        if higher:
            return (
                "Sentences are longer than the baseline. Check whether long "
                "sentences can be split without altering meaning."
            )
        return (
            "Sentences are shorter than the baseline. Check whether the text "
            "reads as choppy or whether closely related sentences should be "
            "joined."
        )
    if feature in {"ttr", "mattr_50", "mtld", "hdd_42"}:
        if higher:
            return (
                "Lexical diversity is higher than the baseline. Check for "
                "unnecessary paraphrase or synonym variation that weakens "
                "terminological consistency."
            )
        return (
            "Lexical diversity is lower than the baseline. Check repeated nouns "
            "and verbs; vary wording only where scientific precision is "
            "preserved."
        )
    if feature == "passive_voice_ratio":
        if not higher:
            return None
        return (
            "Passive voice is more frequent than the baseline. Consider active "
            "voice where the actor is known, while preserving the original claim."
        )
    if feature == "mean_dependency_distance":
        if higher:
            return (
                "Syntactic dependencies are longer than the baseline. Consider "
                "unpacking nested clauses if the sentence is hard to follow."
            )
        return (
            "Syntactic dependencies are shorter than the baseline. Check whether "
            "the prose is fragmented or whether relations between clauses are "
            "left implicit."
        )
    if feature in {"mean_dependency_depth", "max_dependency_depth"}:
        if higher:
            return (
                "Syntactic nesting is deeper than the baseline. Consider whether "
                "a nested clause can become a separate sentence."
            )
        return (
            "Syntactic nesting is shallower than the baseline. Check whether the "
            "prose is over-fragmented; do not add complexity for its own sake."
        )
    if feature == "comma_per_1k":
        if higher:
            return (
                "Comma density is higher than the baseline. Check for comma "
                "splices and whether some clauses should be separate sentences."
            )
        return (
            "Comma density is lower than the baseline. Check lists and "
            "non-restrictive clauses for missing punctuation."
        )
    if feature == "semicolon_per_1k":
        if higher:
            return (
                "Semicolon density is higher than the baseline. Check whether a "
                "semicolon is carrying a relation that would be clearer as a "
                "full sentence."
            )
        return (
            "Semicolon density is lower than the baseline. Check whether closely "
            "related clauses would read better joined; do not add semicolons "
            "mechanically."
        )
    if feature == "flesch_reading_ease":
        if higher:
            return None
        return (
            "Readability is lower than the baseline. Consider clearer phrasing "
            "without simplifying the scientific content."
        )
    if feature in {"flesch_kincaid_grade", "gunning_fog"}:
        if not higher:
            return None
        return (
            "Readability grade is higher than the baseline. Check long sentences "
            "and nominalizations only for clarity; do not remove necessary "
            "technical terms."
        )
    return None

_REPETITION_N = 5
_REPETITION_MIN = 2


@dataclass(frozen=True)
class Paragraph:
    paragraph_id: str
    section: str
    section_index: int
    paragraph_index: int
    text: str
    word_count: int


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reliability(word_count: int) -> str:
    if word_count < 50:
        return "low"
    if word_count < 100:
        return "moderate"
    return "ok"


def _has_fact_sensitive_content(text: str) -> bool:
    if _NUMBER_RE.search(text):
        return True
    return any(pattern.search(text) for pattern in _CITATION_RES)


def segment_paper(
    text: str,
    preset: str = "general",
    min_words: int = DEFAULT_MIN_WORDS,
) -> list[Paragraph]:
    """Split a paper into section-aware paragraphs."""

    aliases = aliases_for_preset(preset)
    sections = split_sections(text, aliases)
    if not sections:
        cleaned = clean_section_text(text)
        if not cleaned:
            raise DataValidationError("Paper has no usable paragraphs.")
        sections = []
        from .corpus import Section

        sections = [Section("body", "", cleaned, count_words(cleaned), 0)]
    paragraphs: list[Paragraph] = []
    for section_index, section in enumerate(sections, start=1):
        blocks = [
            clean_section_text(block)
            for block in re.split(r"\n\s*\n", section.text)
        ]
        kept = [block for block in blocks if block and count_words(block) >= min_words]
        if not kept and section.text.strip():
            kept = [clean_section_text(section.text)]
        for paragraph_index, block in enumerate(kept, start=1):
            paragraphs.append(
                Paragraph(
                    paragraph_id=f"S{section_index:02d}P{paragraph_index:03d}",
                    section=section.section,
                    section_index=section_index,
                    paragraph_index=paragraph_index,
                    text=block,
                    word_count=count_words(block),
                )
            )
    if not paragraphs:
        raise DataValidationError("Paper has no usable paragraphs.")
    return paragraphs


def analyze_paragraphs(
    paragraphs: list[Paragraph],
    profile: Mapping[str, Any] | None,
    nlp,
    reference_distances: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    details: list[pd.DataFrame] = []
    for paragraph in paragraphs:
        features = extract_features(paragraph.text, nlp)
        row: dict[str, Any] = {
            "paragraph_id": paragraph.paragraph_id,
            "section": paragraph.section,
            "section_index": paragraph.section_index,
            "paragraph_index": paragraph.paragraph_index,
            "word_count": paragraph.word_count,
            "sentence_count": features.get("sentence_count"),
            "reliability": _reliability(paragraph.word_count),
            "text_hash": _hash_text(paragraph.text),
            "fact_sensitive": _has_fact_sensitive_content(paragraph.text),
        }
        for metric in KEY_METRICS:
            row[metric] = features.get(metric, math.nan)
        if profile is not None:
            comparison = compare_features(
                features,
                profile,
                section=paragraph.section,
                min_group_n=int(profile.get("min_group_n", 3)),
                target_id=paragraph.paragraph_id,
            )
            if not comparison.empty and "scale_source" in comparison.columns:
                comparison = comparison.loc[
                    comparison["scale_source"] != "floor"
                ].copy()
            if not comparison.empty:
                summary = summarize_comparison(
                    comparison,
                    reference_distances=reference_distances,
                    target_id=paragraph.paragraph_id,
                    target_section=paragraph.section,
                )
                for key in (
                    "n_features",
                    "n_features_all",
                    "median_abs_z",
                    "median_abs_z_all",
                    "p90_abs_z",
                    "max_abs_z",
                    "frac_within_2sd",
                    "n_extreme_2sd",
                    "profile_distance",
                    "profile_distance_all",
                    "distance_percentile",
                    "consistency_band",
                    "top_feature",
                    "top_feature_all",
                    "top_definition",
                ):
                    row[key] = summary.get(key)
                row["profile_scope"] = comparison["profile_scope"].iloc[0]
                details.append(comparison)
            else:
                for key in (
                    "n_features", "n_features_all", "median_abs_z",
                    "median_abs_z_all", "p90_abs_z", "max_abs_z",
                    "frac_within_2sd", "n_extreme_2sd", "profile_distance",
                    "profile_distance_all", "distance_percentile",
                    "consistency_band", "top_feature", "top_feature_all",
                    "top_definition",
                ):
                    row[key] = "" if key.startswith("top_") else math.nan
                row["profile_scope"] = ""
        else:
            for key in (
                "n_features", "n_features_all", "median_abs_z",
                "median_abs_z_all", "p90_abs_z", "max_abs_z",
                "frac_within_2sd", "n_extreme_2sd", "profile_distance",
                "profile_distance_all", "distance_percentile",
                "consistency_band", "top_feature", "top_feature_all",
                "top_definition",
            ):
                row[key] = "" if key.startswith("top_") else math.nan
            row["profile_scope"] = ""
        rows.append(row)
    frame = pd.DataFrame(rows)
    detail_frame = (
        pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    )
    return frame, detail_frame


def within_paper_consistency(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare paragraphs with their own section's median, not the author profile."""

    features = [
        feature for feature in (
            "sentence_length_mean", "sentence_length_cv", "ttr", "mattr_50",
            "comma_per_1k", "semicolon_per_1k", "passive_voice_ratio",
            "mean_dependency_distance",
        ) if feature in frame.columns
    ]
    out = frame.copy()
    out["paper_consistency_feature"] = ""
    out["paper_consistency_z"] = math.nan
    out["paper_consistency_flag"] = False
    long_rows: list[dict[str, Any]] = []
    for section, subset in out.groupby("section", sort=False):
        if len(subset) < 3:
            continue
        best_features: dict[int, tuple[float, str]] = {}
        for feature in features:
            values = pd.to_numeric(subset[feature], errors="coerce")
            median = float(values.median())
            mad = float((values - median).abs().median())
            q25, q75 = np.nanquantile(values.dropna(), [0.25, 0.75]) if values.notna().any() else (math.nan, math.nan)
            scale = 1.4826 * mad
            if not math.isfinite(scale) or scale <= 0:
                scale = (q75 - q25) / 1.349 if math.isfinite(q75 - q25) else math.nan
            if not math.isfinite(scale) or scale <= 0:
                continue
            for index, value in values.items():
                if not math.isfinite(value):
                    continue
                z_value = (float(value) - median) / scale
                long_rows.append(
                    {
                        "paragraph_id": out.at[index, "paragraph_id"],
                        "section": section,
                        "feature": feature,
                        "value": float(value),
                        "section_median": median,
                        "robust_z": z_value,
                        "abs_z": abs(z_value),
                        "flag_2sd": abs(z_value) >= 2.0,
                    }
                )
                current = best_features.get(index, (0.0, ""))
                if abs(z_value) > current[0]:
                    best_features[index] = (abs(z_value), feature)
        for index, (abs_z, feature) in best_features.items():
            out.at[index, "paper_consistency_feature"] = feature
            out.at[index, "paper_consistency_z"] = abs_z
            out.at[index, "paper_consistency_flag"] = abs_z >= 2.0
    return out, pd.DataFrame(long_rows)


def repeated_phrases(
    paragraphs: list[Paragraph],
    n: int = _REPETITION_N,
    min_count: int = _REPETITION_MIN,
) -> pd.DataFrame:
    occurrences: dict[tuple[str, ...], set[str]] = {}
    for paragraph in paragraphs:
        tokens = re.findall(r"[a-z']+", paragraph.text.lower())
        for index in range(len(tokens) - n + 1):
            gram = tuple(tokens[index : index + n])
            content = sum(token not in _STOPWORDS for token in gram)
            if content < 2:
                continue
            occurrences.setdefault(gram, set()).add(paragraph.paragraph_id)
    rows = [
        {
            "phrase": " ".join(gram),
            "n_paragraphs": len(paragraphs_found),
            "paragraph_ids": "; ".join(sorted(paragraphs_found)),
        }
        for gram, paragraphs_found in occurrences.items()
        if len(paragraphs_found) >= min_count
    ]
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(
        ["n_paragraphs", "phrase"], ascending=[False, True]
    ).reset_index(drop=True)


def _suggestion_rows(
    frame: pd.DataFrame,
    details: pd.DataFrame,
    phrases: pd.DataFrame,
    max_per_paragraph: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    details_by_paragraph: dict[str, pd.DataFrame] = {}
    if not details.empty:
        for paragraph_id, subset in details.groupby("target_id", sort=False):
            details_by_paragraph[str(paragraph_id)] = subset
    fact_lookup = {
        str(row["paragraph_id"]): bool(row["fact_sensitive"])
        for _, row in frame.iterrows()
    }
    for _, paragraph in frame.iterrows():
        paragraph_id = str(paragraph["paragraph_id"])
        candidates: list[dict[str, Any]] = []
        detail = details_by_paragraph.get(paragraph_id)
        if detail is not None and not detail.empty:
            usable = detail.loc[
                (detail["abs_z"] >= 2.0)
                & (~detail["length_mechanical"])
                & (detail["feature"].isin(_FEATURE_CATEGORY))
            ].sort_values("abs_z", ascending=False)
            for _, item in usable.iterrows():
                feature = str(item["feature"])
                category = _FEATURE_CATEGORY[feature]
                advice = _suggest_for_feature(feature, float(item["robust_z"]))
                if advice is None:
                    continue
                candidates.append(
                    {
                        "paragraph_id": paragraph_id,
                        "section": paragraph["section"],
                        "category": category,
                        "priority": "high" if item["abs_z"] >= 3 else "medium",
                        "feature": item["feature"],
                        "observation": item["explanation"],
                        "suggestion": advice
                        + " Preserve numbers, citations, hedges, and claims.",
                        "evidence": (
                            f"robust_z={item['robust_z']:+.2f}; "
                            f"percentile={item['approx_percentile']:.0f}"
                            if math.isfinite(item["approx_percentile"])
                            else f"robust_z={item['robust_z']:+.2f}"
                        ),
                        "fact_sensitive": fact_lookup.get(paragraph_id, False),
                    }
                )
        if (
            not candidates
            and bool(paragraph.get("paper_consistency_flag", False))
            and paragraph.get("paper_consistency_feature")
        ):
            feature = str(paragraph["paper_consistency_feature"])
            candidates.append(
                {
                    "paragraph_id": paragraph_id,
                    "section": paragraph["section"],
                    "category": "consistency",
                    "priority": "medium",
                    "feature": feature,
                    "observation": (
                        f"This paragraph differs from its own section norm on "
                        f"{feature} (|z|={float(paragraph.get('paper_consistency_z', 0.0)):.2f})."
                    ),
                    "suggestion": (
                        "Check whether the difference is intentional for this "
                        "paragraph; align terminology or structure only if it "
                        "improves clarity. Preserve numbers, citations, hedges, "
                        "and claims."
                    ),
                    "evidence": f"paper_consistency={feature}",
                    "fact_sensitive": fact_lookup.get(paragraph_id, False),
                }
            )
        for candidate in candidates[:max_per_paragraph]:
            rows.append(candidate)
    if not phrases.empty:
        phrase_rows = phrases.head(5)
        fallback_id = str(frame.iloc[0]["paragraph_id"]) if not frame.empty else ""
        fallback_section = str(frame.iloc[0]["section"]) if not frame.empty else ""
        for _, phrase in phrase_rows.iterrows():
            phrase_ids = [
                item.strip()
                for item in str(phrase["paragraph_ids"]).split(";")
                if item.strip()
            ]
            paragraph_id = phrase_ids[0] if phrase_ids else fallback_id
            match = frame.loc[frame["paragraph_id"].astype(str) == paragraph_id]
            section = (
                str(match.iloc[0]["section"]) if not match.empty else fallback_section
            )
            fact_sensitive = (
                bool(match.iloc[0]["fact_sensitive"]) if not match.empty else False
            )
            rows.append(
                {
                    "paragraph_id": paragraph_id,
                    "section": section,
                    "category": "consistency",
                    "priority": "low",
                    "feature": "repeated_phrase",
                    "observation": (
                        f"The phrase '{phrase['phrase']}' appears in "
                        f"{int(phrase['n_paragraphs'])} paragraphs."
                    ),
                    "suggestion": (
                        "Confirm whether this repetition is intentional standard "
                        "terminology; otherwise consolidate it without changing "
                        "the underlying claims."
                    ),
                    "evidence": f"paragraphs={phrase['paragraph_ids']}",
                    "fact_sensitive": fact_sensitive,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result.insert(
        0,
        "suggestion_id",
        [f"SUG-{index:04d}" for index in range(1, len(result) + 1)],
    )
    return result


def _write_csv(frame: pd.DataFrame, path: Path) -> str | None:
    if frame is None or frame.empty:
        return None
    frame.to_csv(path, index=False)
    return path.name


def write_review_report(
    path: str | Path,
    paper_path: Path,
    frame: pd.DataFrame,
    suggestions: pd.DataFrame,
    phrases: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> Path:
    path = Path(path)
    lines = [
        "# Academic Writing Review",
        "",
        f"- Paper: `{paper_path.name}`",
        f"- Paragraphs: **{len(frame)}**; sections: **{frame['section'].nunique()}**; "
        f"words: **{int(frame['word_count'].sum())}**.",
        f"- Profile author: `{metadata.get('profile_author', 'none')}`; "
        f"profile documents: **{metadata.get('profile_documents', 'NA')}**.",
        "",
        "> This review is descriptive. It is not an AI detector, an authorship "
        "decision, or a humanization tool. Suggestions are proposals, not "
        "automatic edits.",
        "",
    ]
    warnings = metadata.get("warnings", [])
    if warnings:
        lines += ["**Warnings**", ""]
        lines += [f"- {warning}" for warning in warnings]
        lines.append("")
    lines += [
        "## 1. Paragraph diagnostics",
        "",
        md_table(
            frame.sort_values("profile_distance", ascending=False, na_position="last")
            if "profile_distance" in frame
            else frame,
            columns=[
                "paragraph_id", "section", "word_count", "reliability",
                "profile_distance", "distance_percentile", "max_abs_z",
                "n_extreme_2sd", "top_feature",
            ],
            max_rows=25,
        ),
        "",
        "`profile_distance` is the median absolute robust z over style features. "
        "Paragraphs under 100 words are marked low/moderate reliability.",
        "",
        "## 2. Suggestions",
        "",
    ]
    if suggestions.empty:
        lines.append("_No suggestions were generated._")
    else:
        for priority in ("high", "medium", "low"):
            subset = suggestions.loc[suggestions["priority"] == priority]
            if subset.empty:
                continue
            lines += [f"### {priority.capitalize()} priority", ""]
            for _, suggestion in subset.iterrows():
                lines += [
                    f"- **{suggestion['suggestion_id']} · {suggestion['paragraph_id']} "
                    f"({suggestion['section']}) · {suggestion['category']}**",
                    f"  - Observation: {suggestion['observation']}",
                    f"  - Suggestion: {suggestion['suggestion']}",
                    f"  - Evidence: `{suggestion['evidence']}`",
                ]
            lines.append("")
    lines += [
        "## 3. Repeated phrases",
        "",
        md_table(phrases, columns=["phrase", "n_paragraphs", "paragraph_ids"], max_rows=15),
        "",
        "## 4. Revision protocol",
        "",
        "1. Review a suggestion before editing; ignore any suggestion that would "
        "change the scientific claim.",
        "2. Preserve numbers, citations, abbreviations, hedges, and negation.",
        "3. Apply edits paragraph by paragraph.",
        "4. Run `verify-revision --original ... --revised ...` and resolve every "
        "critical fact difference.",
        "5. Append the applied edit to the revision log with `review-record`.",
        "",
        "## 5. Measurement guardrails",
        "",
        "1. Paragraph-level statistics are noisy; short paragraphs are flagged.",
        "2. Section-aware baselines require enough author samples.",
        "3. A profile describes observed writing, not a true style distribution.",
        "4. No suggestion is an AI-origin probability or an authorship claim.",
        "",
        "## 6. Output files",
        "",
    ]
    for name, filename in metadata.get("outputs", {}).items():
        lines.append(f"- `{filename}` — {name.replace('_', ' ')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_review_html(
    path: str | Path,
    paper_path: Path,
    frame: pd.DataFrame,
    suggestions: pd.DataFrame,
    phrases: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> Path:
    path = Path(path)
    cards = [
        ("Paragraphs", len(frame)),
        ("Sections", frame["section"].nunique()),
        ("Words", int(frame["word_count"].sum())),
        ("Suggestions", len(suggestions)),
        ("Profile author", metadata.get("profile_author", "none")),
    ]
    card_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(str(value))}</div></div>'
        for label, value in cards
    )

    def table(frame_in: pd.DataFrame, columns: list[str], max_rows: int = 25) -> str:
        if frame_in is None or frame_in.empty:
            return '<p class="muted">No eligible data.</p>'
        selected = [column for column in columns if column in frame_in.columns]
        header = "".join(f"<th>{html.escape(column)}</th>" for column in selected)
        rows = "".join(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(row[column]) if row[column] is not None else '—')}</td>"
                for column in selected
            )
            + "</tr>"
            for _, row in frame_in.head(max_rows).iterrows()
        )
        return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"

    suggestion_html = ""
    if not suggestions.empty:
        for priority in ("high", "medium", "low"):
            subset = suggestions.loc[suggestions["priority"] == priority]
            if subset.empty:
                continue
            suggestion_html += f"<h3>{priority.capitalize()} priority</h3><ul>"
            for _, suggestion in subset.iterrows():
                suggestion_html += (
                    f"<li><strong>{html.escape(str(suggestion['suggestion_id']))} · "
                    f"{html.escape(str(suggestion['paragraph_id']))} · "
                    f"{html.escape(str(suggestion['category']))}</strong>"
                    f"<br/><em>Observation:</em> {html.escape(str(suggestion['observation']))}"
                    f"<br/><em>Suggestion:</em> {html.escape(str(suggestion['suggestion']))}"
                    f"<br/><small>Evidence: {html.escape(str(suggestion['evidence']))}</small></li>"
                )
            suggestion_html += "</ul>"
    else:
        suggestion_html = '<p class="muted">No suggestions were generated.</p>'
    css = """
    body{margin:0;background:#f4f6f8;color:#1f2933;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
    .wrap{max-width:1180px;margin:0 auto;padding:32px 22px 60px}
    header{border-bottom:3px solid #1f2933;padding-bottom:16px;margin-bottom:20px}
    h1{margin:0 0 6px;font-size:26px} h2{margin:28px 0 10px;font-size:19px}
    .sub{color:#52606d;font-size:13px}
    .banner{background:#fff8e1;border:1px solid #f0d58c;padding:10px 14px;border-radius:10px;margin:14px 0;font-size:13px}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
    .card{background:#fff;border:1px solid #d9e2ec;border-radius:12px;padding:14px}
    .label{color:#627d98;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
    .value{font-size:21px;font-weight:650;margin-top:4px}
    .panel{background:#fff;border:1px solid #d9e2ec;border-radius:14px;padding:18px;margin:14px 0;overflow:auto}
    table{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0}
    th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e4e7eb;vertical-align:top}
    th{background:#f0f4f8;color:#334e68}
    .muted{color:#7b8794;font-size:12px}
    """
    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Academic Writing Review</title><style>{css}</style></head><body><div class="wrap">
<header><h1>Academic Writing Review</h1>
<div class="sub">{html.escape(paper_path.name)} · descriptive, evidence-linked, fact-preserving</div></header>
<div class="banner"><strong>Not a detector.</strong> This report proposes clarity and consistency edits; it does not judge authorship or AI origin and does not rewrite text automatically.</div>
<div class="cards">{card_html}</div>
<h2>1. Paragraph diagnostics</h2><div class="panel">
{table(frame.sort_values('profile_distance', ascending=False, na_position='last') if 'profile_distance' in frame else frame,
       ['paragraph_id','section','word_count','reliability','profile_distance','distance_percentile','max_abs_z','top_feature'])}
</div>
<h2>2. Suggestions</h2><div class="panel">{suggestion_html}</div>
<h2>3. Repeated phrases</h2><div class="panel">
{table(phrases, ['phrase','n_paragraphs','paragraph_ids'], 15)}
</div>
<h2>4. Revision protocol and guardrails</h2><div class="panel"><ol class="muted">
<li>Review every suggestion before editing; reject anything that changes the claim.</li>
<li>Preserve numbers, citations, abbreviations, hedges, and negation.</li>
<li>Run fact verification after every revision round.</li>
<li>Record applied edits in the revision log.</li>
<li>Paragraph-level statistics are noisy; short paragraphs are flagged.</li>
</ol></div>
</div></body></html>"""
    path.write_text(html_text, encoding="utf-8")
    return path


def _suggestion_log_entries(
    suggestions: pd.DataFrame,
    frame: pd.DataFrame,
    paper_path: Path,
    profile: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    hashes = {
        str(row["paragraph_id"]): {
            "text_hash": str(row["text_hash"]),
            "word_count": int(row["word_count"]),
            "section": str(row["section"]),
        }
        for _, row in frame.iterrows()
    }
    entries: list[dict[str, Any]] = []
    for _, suggestion in suggestions.iterrows():
        paragraph_id = str(suggestion["paragraph_id"])
        meta = hashes.get(paragraph_id, {})
        entries.append(
            {
                "schema": "academic-stats-revision-log/v1",
                "created_utc": datetime.now(UTC).isoformat(),
                "paper": str(paper_path),
                "profile_author": profile.get("author_id") if profile else None,
                "suggestion_id": str(suggestion["suggestion_id"]),
                "paragraph_id": paragraph_id,
                "section": meta.get("section", str(suggestion["section"])),
                "original_sha256": meta.get("text_hash"),
                "original_word_count": meta.get("word_count"),
                "category": str(suggestion["category"]),
                "priority": str(suggestion["priority"]),
                "feature": str(suggestion["feature"]),
                "observation": str(suggestion["observation"]),
                "suggestion": str(suggestion["suggestion"]),
                "evidence": str(suggestion["evidence"]),
                "fact_sensitive": bool(suggestion["fact_sensitive"]),
                "status": "proposed",
                "applied": False,
            }
        )
    return entries


def review_paper(
    paper_path: str | Path,
    output_dir: str | Path,
    profile: Mapping[str, Any] | None = None,
    features_path: str | Path | None = None,
    author_id: str | None = None,
    preset: str = "general",
    min_words: int = DEFAULT_MIN_WORDS,
    max_suggestions: int = DEFAULT_MAX_SUGGESTIONS,
    spacy_model: str = "en_core_web_sm",
) -> dict[str, Any]:
    """Run a paragraph review and write all artifacts."""

    paper_path = Path(paper_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    text = read_text_file(paper_path)
    warnings: list[str] = []
    if profile is not None and features_path is not None:
        raise DataValidationError(
            "Provide either a profile or a features table, not both."
        )
    if profile is None and features_path and author_id:
        profile = build_stylometric_profile(
            load_features(features_path),
            author_id,
            group_by="section",
        )
        warnings.append(
            "Profile built from --features/--author-id in this run."
        )
    if profile is not None and author_id and str(profile.get("author_id")) != str(author_id):
        raise DataValidationError(
            f"Profile author {profile.get('author_id')!r} does not match {author_id!r}."
        )
    if profile is None:
        warnings.append(
            "No author profile supplied: profile-distance diagnostics are unavailable; "
            "only within-paper consistency and repetition checks are reported."
        )
    paragraphs = segment_paper(text, preset=preset, min_words=min_words)
    nlp = load_nlp(spacy_model)
    frame, details = analyze_paragraphs(
        paragraphs,
        profile,
        nlp,
        reference_distances=profile.get("reference_distances", []) if profile else [],
    )
    frame, consistency = within_paper_consistency(frame)
    phrases = repeated_phrases(paragraphs)
    suggestions = _suggestion_rows(frame, details, phrases, max_suggestions)

    outputs: dict[str, str | None] = {
        "paragraphs": _write_csv(frame, output_path / "paragraph_review.csv"),
        "features": _write_csv(details, output_path / "paragraph_feature_details.csv"),
        "consistency": _write_csv(consistency, output_path / "paper_consistency.csv"),
        "phrases": _write_csv(phrases, output_path / "repeated_phrases.csv"),
        "suggestions": _write_csv(suggestions, output_path / "suggestions.csv"),
    }
    log_entries = _suggestion_log_entries(suggestions, frame, paper_path, profile)
    log_path = output_path / "revision_log.jsonl"
    log_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in log_entries)
        + ("\n" if log_entries else ""),
        encoding="utf-8",
    )
    metadata: dict[str, Any] = {
        "schema": REVIEW_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "paper": str(paper_path.resolve()),
        "profile_author": profile.get("author_id") if profile else None,
        "profile_documents": profile.get("metadata", {}).get("n_documents") if profile else None,
        "preset": preset,
        "min_words": int(min_words),
        "max_suggestions": int(max_suggestions),
        "counts": {
            "n_paragraphs": int(len(frame)),
            "n_sections": int(frame["section"].nunique()),
            "n_words": int(frame["word_count"].sum()),
            "n_suggestions": int(len(suggestions)),
            "n_fact_sensitive_paragraphs": int(frame["fact_sensitive"].sum()),
        },
        "warnings": warnings,
        "outputs": outputs,
    }
    outputs["revision_log"] = "revision_log.jsonl"
    outputs["report"] = "review_report.md"
    outputs["report_html"] = "review_report.html"
    metadata["outputs"] = {key: value for key, value in outputs.items() if value}
    write_review_report(
        output_path / "review_report.md",
        paper_path,
        frame,
        suggestions,
        phrases,
        metadata,
    )
    write_review_html(
        output_path / "review_report.html",
        paper_path,
        frame,
        suggestions,
        phrases,
        metadata,
    )
    (output_path / "review_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


# ---------------------------------------------------------------------------
# Fact preservation and revision records
# ---------------------------------------------------------------------------


def extract_facts(text: str) -> dict[str, Counter]:
    numbers = Counter(match.group(0) for match in _NUMBER_RE.finditer(text))
    citations: Counter = Counter()
    for pattern in _CITATION_RES:
        citations.update(match.group(0) for match in pattern.finditer(text))
    abbreviations = Counter(_ABBREVIATION_RE.findall(text))
    tokens = Counter(re.findall(r"[A-Za-z']+", text.lower()))
    hedges = Counter({token: count for token, count in tokens.items() if token in _HEDGES})
    negations = Counter({token: count for token, count in tokens.items() if token in _NEGATIONS})
    return {
        "numbers": numbers,
        "citations": citations,
        "abbreviations": abbreviations,
        "hedges": hedges,
        "negations": negations,
    }


def _counter_diff(original: Counter, revised: Counter) -> dict[str, list[str]]:
    return {
        "removed": list((original - revised).elements()),
        "added": list((revised - original).elements()),
    }


def compare_facts(original: str, revised: str) -> dict[str, Any]:
    before = extract_facts(original)
    after = extract_facts(revised)
    categories = {}
    for name in before:
        categories[name] = _counter_diff(before[name], after[name])
    critical = any(
        categories[name]["removed"] or categories[name]["added"]
        for name in ("numbers", "citations")
    )
    warnings = any(
        categories[name]["removed"] or categories[name]["added"]
        for name in ("abbreviations", "hedges", "negations")
    )
    return {
        "critical": bool(critical),
        "warning": bool(warnings),
        "categories": categories,
    }


def compare_documents(
    original_text: str,
    revised_text: str,
    preset: str = "general",
) -> dict[str, Any]:
    original_paragraphs = segment_paper(original_text, preset=preset, min_words=1)
    revised_paragraphs = segment_paper(revised_text, preset=preset, min_words=1)
    aligned = len(original_paragraphs) == len(revised_paragraphs)
    paragraph_diffs: list[dict[str, Any]] = []
    if aligned:
        pairs = zip(original_paragraphs, revised_paragraphs, strict=False)
        for original, revised in pairs:
            diff = compare_facts(original.text, revised.text)
            if diff["critical"] or diff["warning"] or original.text != revised.text:
                paragraph_diffs.append(
                    {
                        "paragraph_id": original.paragraph_id,
                        "section": original.section,
                        "word_count_before": original.word_count,
                        "word_count_after": revised.word_count,
                        **diff,
                    }
                )
    document_diff = compare_facts(original_text, revised_text)
    return {
        "aligned_by_index": aligned,
        "n_original_paragraphs": len(original_paragraphs),
        "n_revised_paragraphs": len(revised_paragraphs),
        "paragraph_diffs": paragraph_diffs,
        "document_diff": document_diff,
        "critical": document_diff["critical"],
        "warning": document_diff["warning"],
    }


def write_fact_diff_report(
    path: str | Path,
    result: Mapping[str, Any],
    original_path: Path,
    revised_path: Path,
) -> Path:
    path = Path(path)
    lines = [
        "# Revision Fact Check",
        "",
        f"- Original: `{original_path.name}`",
        f"- Revised: `{revised_path.name}`",
        f"- Paragraph alignment: **{'by index' if result['aligned_by_index'] else 'document-level (paragraph counts differ)'}**",
        f"- Critical change: **{'YES' if result['critical'] else 'no'}**",
        f"- Warning-level change: **{'YES' if result['warning'] else 'no'}**",
        "",
    ]
    document = result["document_diff"]
    for name, diff in document["categories"].items():
        if not diff["removed"] and not diff["added"]:
            continue
        lines += [
            f"## {name.capitalize()}",
            "",
            f"- Removed: {', '.join(diff['removed']) if diff['removed'] else '—'}",
            f"- Added: {', '.join(diff['added']) if diff['added'] else '—'}",
            "",
        ]
    if not any(
        diff["removed"] or diff["added"]
        for diff in document["categories"].values()
    ):
        lines.append("_No fact-token differences were detected._")

    critical_paragraphs = [
        paragraph for paragraph in result["paragraph_diffs"]
        if paragraph["critical"] or paragraph["warning"]
    ]
    if critical_paragraphs:
        lines += ["## Paragraph-level changes", ""]
        for paragraph in critical_paragraphs:
            flags = []
            if paragraph["critical"]:
                flags.append("**critical**")
            if paragraph["warning"]:
                flags.append("warning")
            lines.append(
                f"- `{paragraph['paragraph_id']}` ({paragraph['section']}, "
                f"{paragraph['word_count_before']}→{paragraph['word_count_after']} words): "
                f"{', '.join(flags)}"
            )
            for name, diff in paragraph["categories"].items():
                if diff["removed"] or diff["added"]:
                    lines.append(
                        f"  - {name}: removed "
                        f"{', '.join(diff['removed']) or '—'}; added "
                        f"{', '.join(diff['added']) or '—'}"
                    )
        lines.append("")
    lines += [
        "",
        "Critical means a number or citation changed. Resolve it before treating "
        "the revision as fact-preserving.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def record_revision(
    log_path: str | Path,
    suggestion_id: str,
    paragraph_id: str,
    original_text: str,
    revised_text: str,
    note: str = "",
    preset: str = "general",
) -> dict[str, Any]:
    fact_check = compare_facts(original_text, revised_text)
    entry = {
        "schema": "academic-stats-revision-log/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "suggestion_id": suggestion_id,
        "paragraph_id": paragraph_id,
        "original_sha256": _hash_text(original_text),
        "revised_sha256": _hash_text(revised_text),
        "original_word_count": count_words(original_text),
        "revised_word_count": count_words(revised_text),
        "note": note,
        "status": "applied",
        "applied": True,
        "fact_check": {
            "critical": fact_check["critical"],
            "warning": fact_check["warning"],
            "categories": fact_check["categories"],
        },
    }
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry

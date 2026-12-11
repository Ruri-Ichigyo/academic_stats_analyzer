"""TXT / Markdown corpus parsing into section-level samples.

Raw files are never modified.  Extracted sections are written as new UTF-8
files under the output directory, and a manifest is generated beside them.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .data import DataValidationError, read_text_file

SECTION_ALIASES: dict[str, str] = {
    "abstract": "abstract",
    "summary": "abstract",
    "introduction": "introduction",
    "background": "introduction",
    "related work": "related_work",
    "related works": "related_work",
    "literature review": "related_work",
    "method": "methods",
    "methods": "methods",
    "methodology": "methods",
    "materials and methods": "methods",
    "materials & methods": "methods",
    "experimental setup": "methods",
    "experiments": "methods",
    "results": "results",
    "findings": "results",
    "discussion": "discussion",
    "results and discussion": "results_and_discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "concluding remarks": "conclusion",
    "limitations": "limitations",
    "future work": "future_work",
    "references": "references",
    "bibliography": "references",
    "acknowledgements": "acknowledgements",
    "acknowledgments": "acknowledgements",
    "appendix": "appendix",
    "supplementary material": "appendix",
    "supplementary materials": "appendix",
}

MEDICAL_SECTION_ALIASES: dict[str, str] = {
    "patients and methods": "methods",
    "patients and materials": "methods",
    "study design": "methods",
    "study population": "methods",
    "participants": "methods",
    "outcome measures": "methods",
    "statistical analysis": "methods",
    "data analysis": "methods",
    "ethical approval": "methods",
    "ethics statement": "methods",
    "trial registration": "methods",
    "strengths and limitations": "limitations",
    "clinical implications": "discussion",
    "generalizability": "discussion",
}

SECTION_PRESETS: dict[str, dict[str, str]] = {
    "general": SECTION_ALIASES,
    "medical": {**SECTION_ALIASES, **MEDICAL_SECTION_ALIASES},
}


def aliases_for_preset(preset: str) -> dict[str, str]:
    """Return the heading aliases for a parser preset."""

    if preset not in SECTION_PRESETS:
        raise DataValidationError(
            f"Unknown parser preset: {preset!r}. Choose from {sorted(SECTION_PRESETS)}."
        )
    return dict(SECTION_PRESETS[preset])


EXCLUDED_SECTIONS: frozenset[str] = frozenset(
    {"references", "acknowledgements", "appendix"}
)

_MARKDOWN_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_HEADING_NUMBERING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s*")
_SECTION_PREFIX = re.compile(r"^(?:section|chapter)\s+\d+\s*[.:]?\s*", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class Section:
    section: str
    section_raw: str
    text: str
    word_count: int
    level: int = 0


def count_words(text: str) -> int:
    """Alphabetic word count used for manifest filtering (spaCy-independent)."""

    return len(_WORD.findall(text))


def _slugify(value: str, fallback: str = "section") -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_value).strip("_").lower()
    return slug[:60] or fallback


def normalize_section(raw_heading: str, extra_map: dict[str, str] | None = None) -> str:
    """Map a heading to a stable section label, preserving unknown headings."""

    key = raw_heading.strip()
    key = _SECTION_PREFIX.sub("", key)
    key = _HEADING_NUMBERING.sub("", key)
    key = key.strip(" \t:.-–—#*")
    key = re.sub(r"\s+", " ", key).lower()
    if extra_map:
        for original, canonical in extra_map.items():
            if key == str(original).strip().lower():
                return str(canonical).strip() or _slugify(key)
    if key in SECTION_ALIASES:
        return SECTION_ALIASES[key]
    return _slugify(key)


def clean_section_text(
    text: str,
    strip_markdown: bool = True,
    drop_tables: bool = True,
) -> str:
    """Remove markup noise while preserving the author's prose."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"~~~.*?~~~", " ", text, flags=re.DOTALL)

    if strip_markdown:
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
        text = re.sub(
            r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text, flags=re.DOTALL
        )
        text = text.replace("`", "")
    if drop_tables:
        text = "\n".join(
            line for line in text.splitlines() if line.count("|") < 2
        )

    text = re.sub(r"^\s{0,3}#{1,6}\s+.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}>\s?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-+*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_plain_heading(line: str, aliases: dict[str, str]) -> bool:
    candidate = line.strip().strip("*_# ")
    if not candidate or len(candidate) > 80:
        return False
    key = _SECTION_PREFIX.sub("", candidate)
    key = _HEADING_NUMBERING.sub("", key)
    key = key.strip(" \t:.-–—").lower()
    key = re.sub(r"\s+", " ", key)
    if key in aliases:
        return True
    words = candidate.split()
    return (
        candidate.isupper()
        and 2 <= len(words) <= 6
        and not candidate.endswith(".")
        and any(character.isalpha() for character in candidate)
    )


def _parse_markdown_sections(text: str, aliases: dict[str, str]) -> list[Section]:
    matches = list(_MARKDOWN_HEADING.finditer(text))
    if not matches:
        return []

    levels = [len(match.group(1)) for match in matches]
    minimum_level = min(levels)
    top_count = levels.count(minimum_level)
    deeper = [level for level in levels if level > minimum_level]
    if top_count == 1 and deeper:
        # A lone H1 is treated as the document title; sections start one level down.
        section_level = min(deeper)
    else:
        section_level = minimum_level

    section_matches = [
        match for match in matches if len(match.group(1)) == section_level
    ]
    if not section_matches:
        return []

    sections: list[Section] = []
    for match in section_matches:
        start = match.end()
        end = len(text)
        for following in matches:
            if following.start() <= start:
                continue
            if len(following.group(1)) <= section_level:
                end = following.start()
                break
        raw_heading = match.group(2).strip()
        content = clean_section_text(text[start:end])
        if not content:
            continue
        sections.append(
            Section(
                section=normalize_section(raw_heading, aliases),
                section_raw=raw_heading,
                text=content,
                word_count=count_words(content),
                level=section_level,
            )
        )
    return sections


def _parse_plain_sections(text: str, aliases: dict[str, str]) -> list[Section]:
    lines = text.splitlines()
    headings: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        if _is_plain_heading(line, aliases):
            headings.append((index, line.strip().strip("*_# ")))

    if not headings:
        cleaned = clean_section_text(text)
        return [
            Section(
                section="body",
                section_raw="",
                text=cleaned,
                word_count=count_words(cleaned),
                level=0,
            )
        ] if cleaned else []

    # A single heading is only trusted at the beginning of the document.
    if len(headings) == 1 and headings[0][0] > 1:
        cleaned = clean_section_text(text)
        return [
            Section(
                section="body",
                section_raw="",
                text=cleaned,
                word_count=count_words(cleaned),
                level=0,
            )
        ] if cleaned else []

    sections: list[Section] = []
    for position, (line_index, raw_heading) in enumerate(headings):
        start_line = line_index + 1
        end_line = (
            headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        )
        content = clean_section_text("\n".join(lines[start_line:end_line]))
        if not content:
            continue
        sections.append(
            Section(
                section=normalize_section(raw_heading, aliases),
                section_raw=raw_heading,
                text=content,
                word_count=count_words(content),
                level=0,
            )
        )
    return sections


def split_sections(text: str, aliases: dict[str, str] | None = None) -> list[Section]:
    """Split one document into sections, preferring Markdown headings."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    active_aliases = aliases or SECTION_ALIASES
    if _MARKDOWN_HEADING.search(normalized):
        sections = _parse_markdown_sections(normalized, active_aliases)
        if sections:
            return sections
    return _parse_plain_sections(normalized, active_aliases)


def parse_file(
    path: str | Path,
    extra_section_map: dict[str, str] | None = None,
    keep_excluded: bool = False,
    min_words: int = 20,
    strip_markdown: bool = True,
    drop_tables: bool = True,
) -> tuple[list[Section], list[dict[str, Any]]]:
    """Parse one file and return ``(accepted_sections, skipped_records)``."""

    source_path = Path(path)
    text = read_text_file(source_path)
    active_aliases = (
        {**SECTION_ALIASES, **extra_section_map}
        if extra_section_map
        else SECTION_ALIASES
    )
    sections = split_sections(text, active_aliases)
    accepted: list[Section] = []
    skipped: list[dict[str, Any]] = []

    for section in sections:
        if extra_section_map and section.section_raw:
            section = Section(
                section=normalize_section(section.section_raw, active_aliases),
                section_raw=section.section_raw,
                text=section.text,
                word_count=section.word_count,
                level=section.level,
            )
        if section.section in EXCLUDED_SECTIONS and not keep_excluded:
            skipped.append(
                {
                    "file": source_path.name,
                    "section": section.section,
                    "section_raw": section.section_raw,
                    "reason": "excluded section type",
                    "word_count": section.word_count,
                }
            )
            continue
        cleaned = clean_section_text(
            section.text, strip_markdown=strip_markdown, drop_tables=drop_tables
        )
        word_count = count_words(cleaned)
        if word_count < min_words:
            skipped.append(
                {
                    "file": source_path.name,
                    "section": section.section,
                    "section_raw": section.section_raw,
                    "reason": f"below min_words={min_words}",
                    "word_count": word_count,
                }
            )
            continue
        accepted.append(
            Section(
                section=section.section,
                section_raw=section.section_raw,
                text=cleaned,
                word_count=word_count,
                level=section.level,
            )
        )
    return accepted, skipped


def _iter_corpus_files(input_dir: Path, output_dir: Path) -> Iterable[Path]:
    allowed = {".md", ".markdown", ".txt"}
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        if any(part.startswith(".") for part in path.relative_to(input_dir).parts):
            continue
        try:
            path.resolve().relative_to(output_dir.resolve())
            continue
        except ValueError:
            pass
        yield path


def parse_corpus(
    input_dir: str | Path,
    output_dir: str | Path,
    author_id: str,
    source: str,
    domain: str,
    license_name: str,
    min_words: int = 20,
    keep_excluded: bool = False,
    strip_markdown: bool = True,
    drop_tables: bool = True,
    section_map: dict[str, str] | None = None,
    preset: str = "general",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse a directory of TXT/Markdown files into manifest + section files."""

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if not input_path.is_dir():
        raise DataValidationError(f"Corpus directory not found: {input_path}")
    active_aliases = aliases_for_preset(preset)
    if section_map:
        active_aliases.update(
            {str(key).strip().lower(): str(value) for key, value in section_map.items()}
        )
    section_dir = output_path / "sections"
    section_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    seen_documents: set[str] = set()
    seen_samples: set[str] = set()

    for path in _iter_corpus_files(input_path, output_path):
        base_document_id = _slugify(path.stem, fallback="document")
        document_id = base_document_id
        suffix = 2
        while document_id in seen_documents:
            document_id = f"{base_document_id}_{suffix}"
            suffix += 1
        seen_documents.add(document_id)

        sections, file_skipped = parse_file(
            path,
            extra_section_map=active_aliases,
            keep_excluded=keep_excluded,
            min_words=min_words,
            strip_markdown=strip_markdown,
            drop_tables=drop_tables,
        )
        for record in file_skipped:
            skipped.append({**record, "document_id": document_id})
        if not sections:
            skipped.append(
                {
                    "file": path.name,
                    "document_id": document_id,
                    "section": "",
                    "section_raw": "",
                    "reason": "no usable sections",
                    "word_count": 0,
                }
            )
            continue

        file_date = datetime.fromtimestamp(
            path.stat().st_mtime, tz=UTC
        ).date().isoformat()
        for index, section in enumerate(sections, start=1):
            sample_id = f"{document_id}__{section.section}"
            if sample_id in seen_samples:
                sample_id = f"{sample_id}_{index}"
            seen_samples.add(sample_id)
            section_path = section_dir / f"{sample_id}.txt"
            section_path.write_text(section.text + "\n", encoding="utf-8")
            rows.append(
                {
                    "doc_id": sample_id,
                    "text_path": str(
                        section_path.relative_to(output_path)
                    ).replace("\\", "/"),
                    "author_id": author_id,
                    "source": source,
                    "domain": domain,
                    "section": section.section,
                    "license": license_name,
                    "document_id": document_id,
                    "version": "v1",
                    "date": file_date,
                    "language": "en",
                    "section_raw": section.section_raw,
                    "word_count": section.word_count,
                    "split": "",
                    "notes": "",
                }
            )

    if not rows:
        raise DataValidationError(
            "No usable sections were produced. Check file formats, heading "
            "structure, and --min-words."
        )

    columns = [
        "doc_id", "text_path", "author_id", "source", "domain", "section",
        "license", "document_id", "version", "date", "language", "section_raw",
        "word_count", "split", "notes",
    ]
    manifest = pd.DataFrame(rows)[columns]
    manifest_path = output_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary: dict[str, Any] = {
        "input_dir": str(input_path.resolve()),
        "output_dir": str(output_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "n_files": len(seen_documents),
        "n_samples": len(manifest),
        "n_documents": int(manifest["document_id"].nunique()),
        "n_sections": int(manifest["section"].nunique()),
        "total_words": int(manifest["word_count"].sum()),
        "min_words": int(min_words),
        "preset": preset,
        "keep_excluded": bool(keep_excluded),
        "strip_markdown": bool(strip_markdown),
        "drop_tables": bool(drop_tables),
        "section_aliases": SECTION_ALIASES,
        "skipped": skipped,
    }
    (output_path / "parse_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest, summary

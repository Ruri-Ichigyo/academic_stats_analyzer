#!/usr/bin/env python3
"""Paragraph-level review for an English academic paper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT / "lib"))

from academic_stats.cli import main as cli_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Review a paper paragraph by paragraph against an author profile. "
            "Descriptive only: not an AI detector and not an authorship decision."
        )
    )
    parser.add_argument("--paper", required=True, help="Paper in .md or .txt format.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile", default=None, help="stylometry_profile.json.")
    parser.add_argument(
        "--features",
        default=None,
        help="Optional features.csv to build a profile in this run.",
    )
    parser.add_argument(
        "--author-id",
        default=None,
        help="Required with --features; must match the profile author.",
    )
    parser.add_argument(
        "--preset",
        choices=["general", "medical"],
        default="general",
        help="Heading aliases for section detection.",
    )
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--max-suggestions", type=int, default=2)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = [
        "review",
        "--paper",
        args.paper,
        "--output-dir",
        args.output_dir,
        "--preset",
        args.preset,
        "--min-words",
        str(args.min_words),
        "--max-suggestions",
        str(args.max_suggestions),
        "--spacy-model",
        args.spacy_model,
    ]
    if args.profile:
        command += ["--profile", args.profile]
    if args.features:
        command += ["--features", args.features]
    if args.author_id:
        command += ["--author-id", args.author_id]
    return cli_main(command)


if __name__ == "__main__":
    raise SystemExit(main())

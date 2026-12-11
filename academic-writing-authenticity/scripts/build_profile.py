#!/usr/bin/env python3
"""Build a section-aware stylometric profile from a folder of prior papers."""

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
            "Parse prior papers, extract the 55-feature table, and export a "
            "portable stylometry profile. More documents per section produce "
            "more stable baselines."
        )
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--author-id", required=True)
    parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument(
        "--min-group-n",
        type=int,
        default=3,
        help="Minimum samples per section scope before a section baseline is used.",
    )
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    corpus_dir = output_dir / "corpus"
    features_path = output_dir / "features.csv"
    profile_dir = output_dir / "profile"

    steps = [
        [
            "parse",
            "--input-dir",
            args.input_dir,
            "--output-dir",
            str(corpus_dir),
            "--author-id",
            args.author_id,
            "--preset",
            args.preset,
            "--min-words",
            str(args.min_words),
        ],
        [
            "extract",
            "--manifest",
            str(corpus_dir / "manifest.csv"),
            "--output",
            str(features_path),
            "--spacy-model",
            args.spacy_model,
        ],
        [
            "stylometry",
            "--features",
            str(features_path),
            "--author-id",
            args.author_id,
            "--output-dir",
            str(profile_dir),
            "--group-by",
            "section",
            "--min-group-n",
            str(args.min_group_n),
            "--spacy-model",
            args.spacy_model,
        ],
    ]
    for step in steps:
        code = cli_main(step)
        if code != 0:
            return code
    print(f"Profile: {profile_dir / 'stylometry_profile.json'}")
    print(
        "Note: sections with fewer than min-group-n documents fall back to "
        "pooled scales; inspect stylometry_metadata.json and the report."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

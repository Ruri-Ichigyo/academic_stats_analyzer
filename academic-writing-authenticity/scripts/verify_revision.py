#!/usr/bin/env python3
"""Verify that an edit preserved scientific facts."""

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
            "Compare numbers, citations, abbreviations, hedges, and negation "
            "between an original and a revised paper. Exit code 2 means a "
            "number or citation changed."
        )
    )
    parser.add_argument("--original", required=True)
    parser.add_argument("--revised", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cli_main(
        [
            "verify-revision",
            "--original",
            args.original,
            "--revised",
            args.revised,
            "--output-dir",
            args.output_dir,
            "--preset",
            args.preset,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())

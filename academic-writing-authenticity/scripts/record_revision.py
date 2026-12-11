#!/usr/bin/env python3
"""Append an applied revision to the JSONL revision log."""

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
            "Record an applied paragraph edit with before/after hashes and a "
            "fact check. Exit code 2 means the edit changed a number or citation."
        )
    )
    parser.add_argument("--log", required=True, help="revision_log.jsonl path.")
    parser.add_argument("--suggestion-id", required=True)
    parser.add_argument("--paragraph-id", required=True)
    parser.add_argument("--original", required=True, help="Original paragraph text file.")
    parser.add_argument("--revised", required=True, help="Revised paragraph text file.")
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cli_main(
        [
            "review-record",
            "--log",
            args.log,
            "--suggestion-id",
            args.suggestion_id,
            "--paragraph-id",
            args.paragraph_id,
            "--original",
            args.original,
            "--revised",
            args.revised,
            "--note",
            args.note,
            "--preset",
            args.preset,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())

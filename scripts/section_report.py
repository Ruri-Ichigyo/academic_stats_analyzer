#!/usr/bin/env python3
"""Backward-compatible wrapper for ``academic-stats sections``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from academic_stats.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["sections", *sys.argv[1:]]))

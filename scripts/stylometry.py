#!/usr/bin/env python3
"""Build a personal stylometry profile and check target writing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from academic_stats.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["stylometry", *sys.argv[1:]]))

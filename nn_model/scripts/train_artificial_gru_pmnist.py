#!/usr/bin/env python3
"""Backward-compatible wrapper: train matched GRU via train_artificial_baseline.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def main() -> int:
    argv = [sys.executable, str(_ROOT / "train_artificial_baseline.py"), "--model-type", "gru"]
    argv.extend(sys.argv[1:])
    return subprocess.call(argv)


if __name__ == "__main__":
    raise SystemExit(main())

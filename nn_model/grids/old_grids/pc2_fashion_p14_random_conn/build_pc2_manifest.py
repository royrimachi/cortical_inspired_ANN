#!/usr/bin/env python3
"""Build grids/pc2_fashion_p14_random_conn/manifest.json (6 PC2 runs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

FASHION_MANIFEST = ROOT / "grids" / "fashion_h512_p14" / "manifest.json"
RANDOM_CONN_MANIFEST = ROOT / "grids" / "random_conn_ablation" / "manifest.json"
OUT = Path(__file__).resolve().parent / "manifest.json"


def main() -> int:
    fashion = json.loads(FASHION_MANIFEST.read_text(encoding="utf-8"))
    random_conn = json.loads(RANDOM_CONN_MANIFEST.read_text(encoding="utf-8"))
    rows = list(fashion["runs"]) + list(random_conn["runs"])
    payload = {
        "grid": "pc2_fashion_p14_random_conn",
        "machine": "PC2",
        "scope": (
            "Fashion-MNIST p14 (4 runs, B-matched art) + "
            "random connectivity p28 re-run (2 bio, heterogeneous builtin tau)"
        ),
        "run_count": len(rows),
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

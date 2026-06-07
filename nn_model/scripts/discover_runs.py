#!/usr/bin/env python3
"""List runs discovered under runs/biological/ and runs/artificial/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_discovery import discover_manifest_rows, discover_run_dirs, discovery_index  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Discover thesis runs from bio/art trees.")
    p.add_argument("--json", action="store_true", help="Print manifest rows as JSON.")
    args = p.parse_args(argv)

    discovered = discover_run_dirs(root=ROOT)
    rows = discover_manifest_rows(root=ROOT)
    index = discovery_index(rows, root=ROOT)

    if args.json:
        print(json.dumps({"index": index, "runs": rows}, indent=2))
        return 0

    print(f"Discovered {len(discovered)} run folders with config.json")
    print(f"Manifest rows (incl. synthesized): {len(rows)}")
    if index["pending_train"]:
        print(f"Pending train: {', '.join(index['pending_train'])}")
    print()
    for rid in sorted(discovered):
        print(f"  {rid}")
    for rid in index["pending_train"]:
        if rid not in discovered:
            print(f"  {rid}  (synthesized, not on disk)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

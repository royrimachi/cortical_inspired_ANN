#!/usr/bin/env python3
"""Build grids/thesis_suite/thesis_manifest.json from runs/biological + runs/artificial."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_discovery import discover_manifest_rows, discovery_index  # noqa: E402

OUT = Path(__file__).resolve().parent / "thesis_manifest.json"
EXPECTED_ROWS = 45


def main() -> int:
    rows = discover_manifest_rows(root=ROOT)
    index = discovery_index(rows, root=ROOT)

    if len(rows) != EXPECTED_ROWS:
        print(
            f"warning: expected {EXPECTED_ROWS} manifest rows, got {len(rows)}",
            file=sys.stderr,
        )

    payload = {
        "grid": "thesis_suite",
        "scope": "H512 filesystem discovery (runs/biological + runs/artificial only)",
        "run_count": len(rows),
        "path_encoding": "Use @nn_model/ and @cortical_v2_prep/ prefixes; resolved at train time.",
        "discovery": index,
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} runs)")
    print(f"  on disk: {index['discovered_on_disk']}")
    if index["pending_train"]:
        print(f"  pending_train: {', '.join(index['pending_train'])}")
    print(f"  sample output_dir: {rows[0].get('output_dir')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

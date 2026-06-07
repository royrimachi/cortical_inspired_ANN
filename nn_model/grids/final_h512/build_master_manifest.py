#!/usr/bin/env python3
"""Build master_manifest.json (22-run subset of thesis suite)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import FINAL_RUN_IDS, canonical_run_dir  # noqa: E402
from nn_model.thesis_manifest import build_final_rows  # noqa: E402

OUT = Path(__file__).resolve().parent / "master_manifest.json"


def main() -> int:
    runs = build_final_rows(root=ROOT)
    missing = FINAL_RUN_IDS - {str(r["run_id"]) for r in runs}
    if missing:
        print("error: missing final rows:", sorted(missing), file=sys.stderr)
        return 1

    payload = {
        "grid": "final_h512_master",
        "scope": "H512 p28 (7 axes) + p14 baseline; gru/rnn bio + art B-match",
        "run_count": len(runs),
        "runs": runs,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(runs)} runs)")
    for rid in sorted(FINAL_RUN_IDS):
        print(f"  {rid} -> {canonical_run_dir(rid, root=ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

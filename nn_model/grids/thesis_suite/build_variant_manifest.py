#!/usr/bin/env python3
"""Build a tiny manifest with two safe GRU-bio p28 variants."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent / "thesis_manifest.json"
OUT = Path(__file__).resolve().parent / "variants_p28_manifest.json"

BASELINE_RUN_ID = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"

VARIANTS = (
    (
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_no_dale_plastic",
        "gru_bio_no_dale_plastic",
        "variant_no_dale_plastic",
    ),
    (
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_shared_weff",
        "gru_bio_shared_weff",
        "variant_shared_weff",
    ),
)


def main() -> int:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    rows = list(payload.get("runs", []))
    base = next((r for r in rows if str(r.get("run_id")) == BASELINE_RUN_ID), None)
    if base is None:
        raise SystemExit(f"baseline row not found: {BASELINE_RUN_ID}")

    out_rows: list[dict] = []
    for run_id, cell_type, axis_change in VARIANTS:
        row = dict(base)
        row["run_id"] = run_id
        row["cell_type"] = cell_type
        row["axis_change"] = axis_change
        row["group"] = "variants"
        row["output_dir"] = f"@nn_model/runs/biological/gru/H512/p28/{axis_change}/{run_id}"
        out_rows.append(row)

    out_payload = {
        "grid": "variants_p28",
        "scope": "Two safe GRU-bio variants at p28 baseline",
        "run_count": len(out_rows),
        "path_encoding": "Use @nn_model/ and @cortical_v2_prep/ prefixes; resolved at train time.",
        "runs": out_rows,
    }
    OUT.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(out_rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


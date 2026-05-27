#!/usr/bin/env python3
"""A/B/C parameter ledger for H128 full, H256 full, and H256 sparse (p=28)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts

ROOT = Path(__file__).resolve().parents[1]
ART = (ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
OUT_JSON = (ROOT / "runs" / "biological" / "param_compare_h128_h256_p28.json").resolve()
OUT_CSV = (ROOT / "runs" / "biological" / "param_compare_h128_h256_p28.csv").resolve()

ROWS = [
    ("H128_full", ART / "H128", "gru_bio"),
    ("H128_full", ART / "H128", "rnn_bio_full"),
    ("H256_full", ART / "H256", "gru_bio"),
    ("H256_full", ART / "H256", "rnn_bio_full"),
    ("H256_sparse", ART / "H256_within_fixedk_pure", "gru_bio"),
    ("H256_sparse", ART / "H256_within_fixedk_pure", "rnn_bio_full"),
]


def main() -> int:
    out_rows: list[dict] = []
    for label, art_dir, cell_type in ROWS:
        led = cortical_ledger_from_artifacts(art_dir, pixels_per_step=28, cell_type=cell_type)
        out_rows.append(
            {
                "topology_label": label,
                "artifacts_dir": str(art_dir),
                "cell_type": cell_type,
                "pixels_per_step": 28,
                "A_trainable": int(led.trainable),
                "B_gradient_active": int(led.gradient_active),
                "C_storage": int(led.total_storage),
                "ledger_family": led.family,
                "breakdown": led.breakdown,
            }
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "definition": {
            "A": "trainable parameter count",
            "B": "gradient_active (structural nonzero receiving gradients)",
            "C": "storage (total tensor elements in model)",
        },
        "rows": out_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fieldnames = [
        "topology_label",
        "cell_type",
        "A_trainable",
        "B_gradient_active",
        "C_storage",
        "artifacts_dir",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_CSV}")
    for r in out_rows:
        print(
            f"{r['topology_label']:12} {r['cell_type']:14} "
            f"A={r['A_trainable']:6} B={r['B_gradient_active']:6} C={r['C_storage']:7}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

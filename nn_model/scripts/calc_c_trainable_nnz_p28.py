#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts

ROOT = Path(__file__).resolve().parents[1]
ART = (ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
OUT = (ROOT / "runs" / "biological" / "c_trainable_nnz_targets_p28_full.json").resolve()

TARGETS = [
    ("gru", "H512", ART / "H512_within_fixedk_pure", "gru_bio"),
    ("gru", "H1024", ART / "H1024_within_fixedk_pure", "gru_bio"),
    ("rnnfull", "H512", ART / "H512_within_fixedk_pure", "rnn_bio_full"),
    ("rnnfull", "H1024", ART / "H1024_within_fixedk_pure", "rnn_bio_full"),
]


def main() -> int:
    rows: list[dict] = []
    for fam, htag, art_dir, cell_type in TARGETS:
        led = cortical_ledger_from_artifacts(art_dir, pixels_per_step=28, cell_type=cell_type)
        c_trainable_nnz = int(led.gradient_active)
        rows.append(
            {
                "family": fam,
                "H_tag": htag,
                "artifacts_dir": str(art_dir),
                "cell_type": cell_type,
                "pixels_per_step": 28,
                "C_trainable_nnz": c_trainable_nnz,
                "formula": {
                    "GRU": "nnz(M&col_pv)+nnz(M&col_sst)+nnz(M&col_vip)+nnz(M&col_pc)+3H+thal_active+readout",
                    "RNN_FULL": "nnz(M&col_rec_full)+H+thal_active+readout",
                },
                "ledger_family": led.family,
                "breakdown": led.breakdown,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "definition": "C_trainable_nnz := structural trainable nonzero count; equals gradient_active_B in current ledger.",
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for r in rows:
        print(
            f"{r['family']} {r['H_tag']} p28 C_trainable_nnz={r['C_trainable_nnz']} ({r['cell_type']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from check_sparse_pure_grad import run_grad_smoke

ART = Path("/home/tfg/TFG/PartI/cortical_v2_prep/artifacts")
OUT = Path("/home/tfg/TFG/PartI/nn_model/runs/biological/preflight_sparse_p28_full.json")


def main() -> int:
    plans = [
        ("H512", ART / "H512_within_fixedk_pure", [64, 48, 32]),
        ("H1024", ART / "H1024_within_fixedk_pure", [32, 24, 16]),
    ]
    cell_types = ["gru_bio", "rnn_bio", "rnn_bio_full"]
    rows: list[dict] = []
    for h, adir, batches in plans:
        for ct in cell_types:
            selected = None
            last_error = ""
            for bs in batches:
                try:
                    run_grad_smoke(
                        adir, device="cuda", batch_size=bs, pixels_per_step=28, cell_type=ct
                    )
                    selected = bs
                    break
                except Exception as e:
                    last_error = str(e)
            rows.append(
                {
                    "H": h,
                    "artifacts_dir": str(adir),
                    "cell_type": ct,
                    "batch_size_selected": selected,
                    "status": "ok" if selected is not None else "failed",
                    "last_error": last_error,
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for r in rows:
        print(f"{r['H']} {r['cell_type']} -> {r['batch_size_selected']} ({r['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

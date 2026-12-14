#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from nn_model_biological.common.experiment import RunSpec, run_experiment

ROOT = Path(__file__).resolve().parents[1]
ART = (ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
RUNS = (ROOT / "runs" / "biological").resolve()
TAU_JSON = (
    ROOT.parent
    / "brain_data_extraction"
    / "data"
    / "generated"
    / "prod-run"
    / "membrane_tau_ms.json"
).resolve()

JOBS = [
    # family_dir, htag, artifacts_dir, cell_type, tau_mode, lr, grad_clip
    ("gru", "H512", ART / "H512_within_fixedk_pure", "gru_bio", "defaulttau", 1e-3, 0.0),
    ("gru", "H512", ART / "H512_within_fixedk_pure", "gru_bio", "exttau", 1e-3, 0.0),
    ("gru", "H1024", ART / "H1024_within_fixedk_pure", "gru_bio", "defaulttau", 1e-3, 0.0),
    ("gru", "H1024", ART / "H1024_within_fixedk_pure", "gru_bio", "exttau", 1e-3, 0.0),
    ("rnn", "H512", ART / "H512_within_fixedk_pure", "rnn_bio", "defaulttau_pc", 5e-3, 10.0),
    ("rnn", "H512", ART / "H512_within_fixedk_pure", "rnn_bio", "exttau_pc", 5e-3, 10.0),
    ("rnn", "H1024", ART / "H1024_within_fixedk_pure", "rnn_bio", "defaulttau_pc", 5e-3, 10.0),
    ("rnn", "H1024", ART / "H1024_within_fixedk_pure", "rnn_bio", "exttau_pc", 5e-3, 10.0),
    ("rnnfull", "H512", ART / "H512_within_fixedk_pure", "rnn_bio_full", "defaulttau", 5e-3, 10.0),
    ("rnnfull", "H512", ART / "H512_within_fixedk_pure", "rnn_bio_full", "exttau", 5e-3, 10.0),
    (
        "rnnfull",
        "H1024",
        ART / "H1024_within_fixedk_pure",
        "rnn_bio_full",
        "defaulttau",
        5e-3,
        10.0,
    ),
    ("rnnfull", "H1024", ART / "H1024_within_fixedk_pure", "rnn_bio_full", "exttau", 5e-3, 10.0),
]


def main() -> int:
    if not TAU_JSON.is_file():
        raise FileNotFoundError(f"missing extracted tau json: {TAU_JSON}")

    rows: list[dict] = []
    for fam, htag, art_dir, cell_type, tau_mode, lr, clip in JOBS:
        runs_root = RUNS / fam / f"{htag}_p28_fixedk_pure_{tau_mode}"
        runs_root.mkdir(parents=True, exist_ok=True)
        run_id = f"{fam}_{htag}_p28_fixedk_pure_{tau_mode}"
        is_ext = "exttau" in tau_mode

        spec = RunSpec(
            run_id=run_id,
            run_name=run_id,
            pixels_per_step=28,
            cell_type=cell_type,
            lr=lr,
            lambda_r=1.0,
            lambda_z=1.0,
            lambda_h=1.0,
            epochs=200,
            batch_size=32 if htag == "H1024" else 64,
            grad_clip_max=clip,
            tau_source="extracted" if is_ext else "builtin",  # type: ignore[arg-type]
            tau_config=TAU_JSON if is_ext else None,
            early_stop_patience=10,
            early_stop_min_epochs=25,
            seed=0,
        )

        print(f"\\n=== BIO {run_id} ===")
        res = run_experiment(spec, artifacts_dir=art_dir, runs_root=runs_root, device="cuda")
        rows.append(
            {
                "family": fam,
                "H_tag": htag,
                "run_id": run_id,
                "artifacts_dir": str(art_dir),
                "cell_type": cell_type,
                "tau_mode": tau_mode,
                "pixels_per_step": 28,
                "lr": lr,
                "batch_size": spec.batch_size,
                "best_val_acc": res.best_val_acc,
                "best_epoch": res.best_epoch,
                "final_train_acc": res.final_train_acc,
                "final_val_acc": res.final_val_acc,
                "stop_reason": res.stop_reason,
                "epochs_completed": res.epochs_completed,
                "output_dir": str(res.output_dir),
            }
        )

    summary_csv = RUNS / "bio_sparse_p28_full_summary.csv"
    summary_json = RUNS / "bio_sparse_p28_full_summary.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary_json.write_text(
        json.dumps({"generated_at": datetime.now(UTC).isoformat(), "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {summary_csv}")
    print(f"wrote {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

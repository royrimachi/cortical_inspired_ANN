#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_model.benchmark.param_ledger import ledger_artificial
from nn_model_artificial.config import RunSpec
from nn_model_artificial.experiment import run_experiment
from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
from nn_model_artificial.param_match import solve_hidden_size

ROOT = Path(__file__).resolve().parents[1]
RUNS = (ROOT / "runs" / "artificial").resolve()
C_TARGETS_PATH = (ROOT / "runs" / "biological" / "c_trainable_nnz_targets_p28_full.json").resolve()


def main() -> int:
    if not C_TARGETS_PATH.is_file():
        raise FileNotFoundError(f"missing targets file: {C_TARGETS_PATH}")
    payload = json.loads(C_TARGETS_PATH.read_text(encoding="utf-8"))
    rows_out: list[dict] = []

    for row in payload["rows"]:
        fam = str(row["family"])
        htag = str(row["H_tag"])
        target = int(row["C_trainable_nnz"])
        artifacts_dir = Path(row["artifacts_dir"]).resolve()
        cache_path = artifacts_dir / "pmnist_cache_p28.pt"

        if fam == "gru":
            model_type = "gru"
            h, actual, delta = solve_hidden_size(target, model_type="gru", input_dim=28)
            probe = BaselineGRUModel(28, h)
        elif fam == "rnnfull":
            model_type = "rnn"
            h, actual, delta = solve_hidden_size(target, model_type="rnn", input_dim=28)
            probe = BaselineRNNModel(28, h)
        else:
            continue

        led = ledger_artificial(probe, family=model_type)
        runs_root = RUNS / model_type / "C" / f"{htag}_p28_fixedk_pure_full"
        runs_root.mkdir(parents=True, exist_ok=True)
        run_id = f"art_{model_type}_{htag}_p28_C_full"

        spec = RunSpec(
            run_id=run_id,
            run_name=run_id,
            pixels_per_step=28,
            lr=1e-3,
            epochs=200,
            batch_size=32 if htag == "H1024" else 64,
            weight_decay=0.01,
            grad_clip_max=10.0 if model_type == "rnn" else 0.0,
            early_stop_patience=10,
            early_stop_min_epochs=25,
            seed=0,
            target_trainable=target,
        )

        print(f"\\n=== ART {run_id} target={target} H={h} delta={delta:+d} ===")
        res = run_experiment(
            spec,
            cache_path=cache_path,
            hidden_size=h,
            reference_trainable=target,
            model_type=model_type,
            runs_root=runs_root,
            device="cuda",
            param_ledger={
                "match": "C_trainable_nnz",
                "target": target,
                "baseline": led.to_ab_dict(include_storage=True),
            },
        )

        rows_out.append(
            {
                "family": model_type,
                "source_target_family": fam,
                "H_tag": htag,
                "run_id": run_id,
                "target_C_trainable_nnz": target,
                "hidden_size": h,
                "baseline_trainable": int(res.baseline_trainable),
                "param_match_delta": int(res.baseline_trainable - target),
                "best_val_acc": res.best_val_acc,
                "best_epoch": res.best_epoch,
                "final_train_acc": res.final_train_acc,
                "final_val_acc": res.final_val_acc,
                "stop_reason": res.stop_reason,
                "epochs_completed": res.epochs_completed,
                "output_dir": str(res.output_dir),
            }
        )

    summary_csv = RUNS / "artificial_C_p28_full_summary.csv"
    summary_json = RUNS / "artificial_C_p28_full_summary.json"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    summary_json.write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "rows": rows_out}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {summary_csv}")
    print(f"wrote {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

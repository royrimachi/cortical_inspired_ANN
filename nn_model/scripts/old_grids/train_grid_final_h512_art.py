#!/usr/bin/env python3
"""DEPRECATED: use scripts/train_grid_manifest.py with grids/final_h512/master_manifest.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_MANIFEST = ROOT / "grids" / "old_grids" / "sources" / "final_h512_art_pc2_rnn_manifest.json"
DEFAULT_GRID_DIR = ROOT / "runs" / "grids" / "final_h512_art" / "pc2_rnn"


def _portable_path(raw: str | Path) -> Path:
    p = Path(str(raw)).expanduser()
    s = str(p)
    repo_root = str(ROOT)
    prep_root = str((ROOT.parent / "cortical_v2_prep").resolve())
    bde_root = str((ROOT.parent / "brain_data_extraction").resolve())
    remaps = [
        ("/home/tfg/TFG/PartI/nn_model", repo_root),
        ("/home/andreu-cuina/cortical_inspired_ANN/nn_model", repo_root),
        ("/home/tfg/TFG/PartI/cortical_v2_prep", prep_root),
        ("/home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep", prep_root),
        ("/home/tfg/TFG/PartI/brain_data_extraction", bde_root),
        ("/home/andreu-cuina/cortical_inspired_ANN/brain_data_extraction", bde_root),
    ]
    for old, new in remaps:
        if s.startswith(old):
            return Path(new + s[len(old) :]).expanduser().resolve(strict=False)
    return p.resolve(strict=False)


def _append_error(error_log: Path, run_id: str, exc: Exception) -> None:
    with error_log.open("a", encoding="utf-8") as fp:
        fp.write("\n" + ("=" * 72) + "\n")
        fp.write(f"run_id={run_id}\n")
        fp.write(traceback.format_exc())


def _write_summary(summary_csv: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    from nn_model.benchmark.param_ledger import ledger_artificial
    from nn_model_artificial.config import RunSpec
    from nn_model_artificial.experiment import run_experiment
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
    from nn_model_artificial.param_match import solve_hidden_size

    p = argparse.ArgumentParser(description="Train ART grid from final H512 manifest.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--grid-dir", type=Path, default=DEFAULT_GRID_DIR)
    p.add_argument("--only", type=str, default=None)
    args = p.parse_args(argv)

    manifest_path = _portable_path(args.manifest)
    grid_dir = _portable_path(args.grid_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = grid_dir / "grid_summary.csv"
    error_log = grid_dir / "grid_errors.log"

    only_set: set[str] | None = None
    if args.only:
        only_set = {s.strip() for s in args.only.split(",") if s.strip()}

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict] = []

    for r in payload["runs"]:
        run_id = str(r["run_id"])
        if only_set is not None and run_id not in only_set:
            continue

        model_type = str(r["model_type"])
        if model_type not in ("gru", "rnn"):
            print(f"skip unsupported model_type={model_type} for {run_id}", file=sys.stderr)
            continue

        p_step = int(r["pixels_per_step"])
        input_dim = int(r.get("input_dim", p_step))
        target_b = int(r["reference_target_B"])
        h_manifest = int(r["hidden_size"])
        h_solved, actual, delta = solve_hidden_size(
            target_b, model_type=model_type, input_dim=input_dim
        )
        if h_solved != h_manifest:
            print(
                f"warning: {run_id} manifest H={h_manifest} != solve_hidden_size H={h_solved} "
                f"(using manifest H)",
                file=sys.stderr,
            )
        h = h_manifest

        cache_path = _portable_path(str(r["cache_path"]))
        out_dir = _portable_path(str(r["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)

        if model_type == "gru":
            probe = BaselineGRUModel(input_dim, h)
        else:
            probe = BaselineRNNModel(input_dim, h)
        led = ledger_artificial(probe, family=model_type)

        spec = RunSpec(
            run_id=run_id,
            run_name=run_id,
            pixels_per_step=p_step,
            lr=float(r["lr"]),
            epochs=int(r["epochs"]),
            batch_size=int(r["batch_size"]),
            weight_decay=float(r["weight_decay"]),
            grad_clip_max=float(r["grad_clip_max"]),
            seed=int(r["seed"]),
            early_stop_patience=int(r["early_stop_patience"]),
            early_stop_min_epochs=int(r["early_stop_min_epochs"]),
            output_dir=out_dir,
            target_trainable=target_b,
        )

        row = {
            "run_id": run_id,
            "model_type": model_type,
            "reference_target_B": target_b,
            "hidden_size": h,
            "solved_trainable_expected": actual,
            "status": "pending",
            "output_dir": str(out_dir),
            "baseline_trainable": "",
            "param_match_delta": "",
            "best_val_acc": "",
            "best_epoch": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "error": "",
        }

        try:
            print(f"training {run_id} H={h} target_B={target_b} -> {out_dir}", flush=True)
            res = run_experiment(
                spec,
                cache_path=cache_path,
                hidden_size=h,
                reference_trainable=target_b,
                model_type=model_type,
                runs_root=out_dir.parent,
                device=str(r.get("device", "cuda")),
                param_ledger={
                    "match_target": r.get("match_target", "gradient_active_B"),
                    "reference_target_B": target_b,
                    "hidden_size_manifest": h,
                    "solve_hidden_size": {"H": h_solved, "actual": actual, "delta": delta},
                    "baseline_probe": led.to_ab_dict(include_storage=True),
                },
            )
            row.update(
                {
                    "status": "ok",
                    "baseline_trainable": res.baseline_trainable,
                    "param_match_delta": int(res.baseline_trainable) - target_b,
                    "best_val_acc": res.best_val_acc,
                    "best_epoch": res.best_epoch,
                    "final_val_acc": res.final_val_acc,
                    "stop_reason": res.stop_reason,
                    "epochs_completed": res.epochs_completed,
                    "output_dir": str(res.output_dir),
                }
            )
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            _append_error(error_log, run_id, exc)

        rows.append(row)

    if not rows:
        print("error: no runs matched manifest/filter", file=sys.stderr)
        return 2

    _write_summary(summary_csv, rows)
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

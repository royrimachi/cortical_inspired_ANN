#!/usr/bin/env python3
"""DEPRECATED: use scripts/train_grid_manifest.py with grids/final_h512/master_manifest.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

from nn_model_biological.common.experiment import RunSpec, run_experiment

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "grids" / "h512_p28_gru_remaining_axes_split" / "pc1_manifest.json"
DEFAULT_GRID_DIR = ROOT / "runs" / "grids" / "h512_p28_gru_remaining_axes_split" / "pc1_grid"


def _portable_path(raw: str | Path) -> Path:
    """Map machine-specific absolute paths to current checkout layout."""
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
    p = argparse.ArgumentParser(
        description="Train H512 p=28 gru_bio remaining-axes grid from manifest."
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Grid manifest JSON (default: grids/h512_p28_gru_remaining_axes_split/pc1_manifest.json)",
    )
    p.add_argument(
        "--grid-dir",
        type=Path,
        default=DEFAULT_GRID_DIR,
        help="Directory for grid_summary.csv and grid_errors.log",
    )
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated run_id filter",
    )
    p.add_argument(
        "--skip-complete",
        action="store_true",
        help="Skip runs whose output_dir already contains best_model.pt",
    )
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

        out_dir = _portable_path(str(r["output_dir"]))
        runs_root = out_dir.parent
        runs_root.mkdir(parents=True, exist_ok=True)

        row = {
            "run_id": run_id,
            "cell_type": r["cell_type"],
            "axis_change": r["axis_change"],
            "run_group": r.get("run_group", ""),
            "lr": r["lr"],
            "checkpoint_every": r["checkpoint_every"],
            "status": "pending",
            "output_dir": str(out_dir),
            "best_val_acc": "",
            "best_epoch": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "error": "",
        }

        if args.skip_complete and (out_dir / "best_model.pt").is_file():
            print(f"skip (complete): {run_id} -> {out_dir}", flush=True)
            row["status"] = "skipped"
            rows.append(row)
            continue

        if out_dir.is_dir() and not (out_dir / "best_model.pt").is_file():
            print(
                f"warning: {out_dir} exists without best_model.pt — training fresh",
                file=sys.stderr,
            )

        spec = RunSpec(
            run_id=run_id,
            run_name=run_id,
            pixels_per_step=int(r["pixels_per_step"]),
            cell_type=str(r["cell_type"]),
            lr=float(r["lr"]),
            lambda_r=float(r["lambda_r"]),
            lambda_z=float(r["lambda_z"]),
            lambda_h=float(r["lambda_h"]),
            readout_pool=str(r["readout_pool"]),
            readout_tail_steps=int(r["readout_tail_steps"]),
            thalamic_targets=tuple(r["input_bins"]),
            readout_bins=tuple(r["readout_bins"]),
            epochs=int(r["epochs"]),
            batch_size=int(r["batch_size"]),
            weight_decay=float(r["weight_decay"]),
            grad_clip_max=float(r["grad_clip_max"]),
            tau_source=str(r["tau_source"]),
            tau_config=_portable_path(r["tau_config"]) if r.get("tau_config") else None,
            early_stop_patience=int(r["early_stop_patience"]),
            early_stop_min_epochs=int(r["early_stop_min_epochs"]),
            early_stop_min_delta=float(r["early_stop_min_delta"]),
            safety_min_epochs=int(r["safety_min_epochs"]),
            safety_memorization_train_acc=float(r["safety_memorization_train_acc"]),
            safety_memorization_gap=float(r["safety_memorization_gap"]),
            safety_val_collapse_acc=float(r["safety_val_collapse_acc"]),
            safety_val_collapse_after_epoch=int(r["safety_val_collapse_after_epoch"]),
            seed=int(r["seed"]),
            checkpoint_every=int(r["checkpoint_every"]),
            save_last_each_epoch=bool(r["save_last_each_epoch"]),
            allow_hparam_override=bool(r["allow_hparam_override"]),
            log_every_batches=int(r["log_every_batches"]),
            max_train_batches=r.get("max_train_batches"),
            max_val_batches=r.get("max_val_batches"),
        )

        try:
            print(f"training {run_id} -> {out_dir}", flush=True)
            res = run_experiment(
                spec,
                artifacts_dir=_portable_path(str(r["artifacts_dir"])),
                runs_root=runs_root,
                device=str(r.get("device", "cuda")),
            )
            row.update(
                {
                    "status": "ok",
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
    failed = [r for r in rows if r["status"] == "failed"]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

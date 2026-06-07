#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import traceback
from pathlib import Path

from nn_model_biological.common.experiment import RunSpec, run_experiment

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "grids" / "old_grids" / "h512_p28_remaining_axes_split" / "pc2_manifest.json"
GRID_DIR = ROOT / "runs" / "grids" / "h512_p28_remaining_axes_split" / "pc2_grid"
GRID_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_CSV = GRID_DIR / "grid_summary.csv"
ERROR_LOG = GRID_DIR / "grid_errors.log"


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


def _append_error(run_id: str, exc: Exception) -> None:
    with ERROR_LOG.open("a", encoding="utf-8") as fp:
        fp.write("\n" + ("=" * 72) + "\n")
        fp.write(f"run_id={run_id}\n")
        fp.write(traceback.format_exc())


def _load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _write_summary(rows: list[dict]) -> None:
    if not rows:
        return
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    payload = _load_manifest()
    rows: list[dict] = []

    for r in payload["runs"]:
        run_id = str(r["run_id"])
        out_dir = _portable_path(str(r["output_dir"]))
        runs_root = out_dir.parent
        runs_root.mkdir(parents=True, exist_ok=True)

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

        row = {
            "run_id": run_id,
            "cell_type": r["cell_type"],
            "axis_change": r["axis_change"],
            "run_group": r["run_group"],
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

        try:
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
            _append_error(run_id, exc)

        rows.append(row)

    _write_summary(rows)
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

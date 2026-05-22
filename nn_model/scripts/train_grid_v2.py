#!/usr/bin/env python3
"""Sequential preproduction grid for PMNIST V2 (Runs 0, A–D)."""
from __future__ import annotations

import argparse
import csv
import gc
import sys
from dataclasses import replace
from pathlib import Path

import torch

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    _ensure_src_on_path()
    from nn_model.v2.device import resolve_device
    from nn_model.v2.experiment import (
        GATE_TARGET_ACC_GRID,
        GATE_TARGET_ACC_STRICT,
        RunSpec,
        run_experiment,
        run_gatekeeper,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, required=True)
    p.add_argument(
        "--runs-root",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "v2_grid",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Training epochs for runs A–D (required; e.g. 6 or 10 for thesis)",
    )
    p.add_argument("--skip-run-0", action="store_true")
    p.add_argument(
        "--strict-gate",
        action="store_true",
        help="Run 0 requires gatekeeper acc >= 0.90 (default: >= 0.25 + finite loss)",
    )
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated run ids, e.g. A,C or 0,A",
    )
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    args = p.parse_args()

    artifacts_dir = args.artifacts_dir.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    only_set: set[str] | None = None
    if args.only:
        only_set = {x.strip().upper() for x in args.only.split(",")}

    summary_rows: list[dict[str, object]] = []

    if not args.skip_run_0 and (only_set is None or "0" in only_set):
        print("\n" + "#" * 72)
        print("  RUN 0 — gatekeeper (single-batch overfit)")
        print("#" * 72)
        gate_target = (
            GATE_TARGET_ACC_STRICT if args.strict_gate else GATE_TARGET_ACC_GRID
        )
        gate = run_gatekeeper(
            artifacts_dir=artifacts_dir,
            device=device,
            target_acc=gate_target,
        )
        summary_rows.append(
            {
                "run_id": "0",
                "p": gate.get("p", ""),
                "T": gate.get("T", ""),
                "lr": 5e-3,
                "pool": "last",
                "best_val_acc": "",
                "best_epoch": "",
                "final_train_acc": gate.get("final_acc", ""),
                "output_dir": "gatekeeper",
                "passed": gate.get("passed", False),
            }
        )
        if not gate.get("passed"):
            print("RUN 0 FAILED — aborting grid")
            return 1
        _cleanup_gpu()

    grid_specs = [
        RunSpec(run_id="A", pixels_per_step=16, lr=1e-3, readout_pool="last", epochs=3),
        RunSpec(run_id="B", pixels_per_step=28, lr=1e-3, readout_pool="last", epochs=3),
        RunSpec(run_id="C", pixels_per_step=16, lr=3e-3, readout_pool="last", epochs=3),
        RunSpec(
            run_id="D",
            pixels_per_step=16,
            lr=1e-3,
            readout_pool="mean_tail",
            readout_tail_steps=5,
            epochs=3,
        ),
    ]

    for base in grid_specs:
        if only_set is not None and base.run_id.upper() not in only_set:
            continue
        spec = replace(
            base,
            epochs=int(args.epochs),
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
        )
        result = run_experiment(
            spec,
            artifacts_dir=artifacts_dir,
            runs_root=runs_root,
            device=device,
        )
        summary_rows.append(
            {
                "run_id": result.run_id,
                "p": spec.pixels_per_step,
                "T": result.seq_len,
                "lr": spec.lr,
                "pool": spec.readout_pool,
                "best_val_acc": result.best_val_acc,
                "best_epoch": result.best_epoch,
                "final_train_acc": result.final_train_acc,
                "output_dir": str(result.output_dir),
                "passed": True,
            }
        )
        _cleanup_gpu()

    summary_path = runs_root / "grid_summary.csv"
    fields = [
        "run_id",
        "p",
        "T",
        "lr",
        "pool",
        "best_val_acc",
        "best_epoch",
        "final_train_acc",
        "output_dir",
        "passed",
    ]
    with summary_path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    print("\n" + "=" * 72)
    print("  GRID SUMMARY")
    print("=" * 72)
    print(
        f"{'id':>4} {'p':>4} {'T':>4} {'lr':>8} {'pool':>10} "
        f"{'best_val':>10} {'best_ep':>8}"
    )
    for row in summary_rows:
        bva = row.get("best_val_acc", "")
        bva_s = f"{float(bva):.4f}" if bva != "" else "—"
        print(
            f"{str(row['run_id']):>4} {str(row['p']):>4} {str(row['T']):>4} "
            f"{row['lr']!s:>8} {str(row['pool']):>10} {bva_s:>10} "
            f"{str(row.get('best_epoch', '')):>8}"
        )
    print(f"\nWrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

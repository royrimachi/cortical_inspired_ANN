"""CLI for a single V2 experiment (delegates to experiment.run_experiment)."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from nn_model.v2.config import V2CellConfig, V2ModelConfig
from nn_model.v2.device import resolve_device
from nn_model.v2.experiment import RunSpec, run_experiment


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Train PMNIST V2 model (single experiment)")
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--runs-root", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--run-id", type=str, default="single")
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--pixels-per-step", type=int, default=16)
    p.add_argument("--readout-pool", choices=("last", "mean_tail"), default="last")
    p.add_argument("--readout-tail-steps", type=int, default=5)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lambda-r", type=float, default=1.0)
    p.add_argument("--lambda-z", type=float, default=1.0)
    p.add_argument("--lambda-h", type=float, default=1.0)
    p.add_argument("--grad-clip-max", type=float, default=0.0)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--log-every-batches", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    cell_cfg = V2CellConfig()
    if args.artifacts_dir is not None:
        cell_cfg = replace(cell_cfg, artifacts_dir=Path(args.artifacts_dir).resolve())
    artifacts_dir = cell_cfg.artifacts_dir

    spec = RunSpec(
        run_id=args.run_id,
        pixels_per_step=args.pixels_per_step,
        lr=args.lr,
        readout_pool=args.readout_pool,
        readout_tail_steps=args.readout_tail_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        grad_clip_max=args.grad_clip_max,
        lambda_r=args.lambda_r,
        lambda_z=args.lambda_z,
        lambda_h=args.lambda_h,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        log_every_batches=args.log_every_batches,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    base_cfg = V2ModelConfig(cell=cell_cfg)
    if args.cache is not None:
        base_cfg = replace(base_cfg, cache_path=Path(args.cache).resolve())

    result = run_experiment(
        spec,
        artifacts_dir=artifacts_dir,
        runs_root=args.runs_root,
        device=resolve_device(args.device),
        model_cfg_base=base_cfg,
    )
    print(
        f"Done run_id={result.run_id} best_val_acc={result.best_val_acc:.4f} "
        f"@ epoch {result.best_epoch} -> {result.output_dir}"
    )


if __name__ == "__main__":
    main()

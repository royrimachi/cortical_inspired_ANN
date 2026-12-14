"""CLI for a single V2 experiment (delegates to experiment.run_experiment)."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from nn_model_biological.common.device import resolve_device
from nn_model_biological.common.experiment import RunSpec, make_run_dir, run_experiment
from nn_model_biological.config import BioCellConfig, BioModelConfig, normalize_cell_type


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Train PMNIST V2 model (single experiment)")
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--runs-root", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--run-id", type=str, default="single")
    p.add_argument(
        "--cell-type",
        type=str,
        default="gru_bio",
        help="gru_bio | rnn_bio | rnn_bio_full (legacy: gru_gated, elman_pc, elman_full)",
    )
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--pixels-per-step", type=int, default=16)
    p.add_argument("--readout-pool", choices=("last", "mean_tail"), default="last")
    p.add_argument("--readout-tail-steps", type=int, default=5)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--epochs", type=int, default=5, help="Global target epoch count")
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
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument(
        "--no-save-last",
        action="store_true",
        help="Disable last_model.pt after each epoch",
    )
    p.add_argument(
        "--resume-run-dir",
        type=Path,
        default=None,
        help="Continue training in-place from an existing run directory",
    )
    p.add_argument(
        "--resume-checkpoint",
        type=str,
        default="auto",
        help="auto | best | last | periodic | path/to.ckpt",
    )
    p.add_argument(
        "--init-from-run",
        type=Path,
        default=None,
        help="Warm-start a new run from a saved run (requires --output-dir or --runs-root)",
    )
    p.add_argument(
        "--init-checkpoint",
        type=str,
        default="auto",
        help="Checkpoint for --init-from-run (default: auto)",
    )
    p.add_argument(
        "--allow-hparam-override",
        action="store_true",
        help="Warm-start only: allow lr/weight_decay to differ from source config",
    )
    args = p.parse_args(argv)

    resuming = args.resume_run_dir is not None
    warm_start = args.init_from_run is not None
    if resuming and warm_start:
        p.error("Use only one of --resume-run-dir or --init-from-run")

    cell_type = normalize_cell_type(args.cell_type)
    cell_cfg = BioCellConfig(cell_type=cell_type)
    if args.artifacts_dir is not None:
        cell_cfg = replace(cell_cfg, artifacts_dir=Path(args.artifacts_dir).resolve())
    artifacts_dir = cell_cfg.artifacts_dir

    output_dir = args.output_dir.resolve() if args.output_dir is not None else None
    if warm_start and output_dir is None:
        if args.runs_root is None:
            p.error("warm-start requires --output-dir or --runs-root")
        placeholder = RunSpec(
            run_id=args.run_id,
            pixels_per_step=args.pixels_per_step,
            lr=args.lr,
            readout_pool=args.readout_pool,
            run_name=args.run_name,
        )
        output_dir = make_run_dir(
            args.runs_root.resolve(),
            placeholder,
            lr=args.lr,
            pool=args.readout_pool,
        )

    if resuming:
        output_dir = args.resume_run_dir.expanduser().resolve()

    spec = RunSpec(
        run_id=args.run_id,
        cell_type=cell_type,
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
        output_dir=output_dir,
        run_name=args.run_name,
        checkpoint_every=args.checkpoint_every,
        save_last_each_epoch=not args.no_save_last,
        allow_hparam_override=args.allow_hparam_override,
    )

    base_cfg = BioModelConfig(cell=cell_cfg)
    if args.cache is not None:
        base_cfg = replace(base_cfg, cache_path=Path(args.cache).resolve())

    resume_ckpt = args.resume_checkpoint if resuming else args.init_checkpoint

    result = run_experiment(
        spec,
        artifacts_dir=artifacts_dir,
        runs_root=args.runs_root,
        device=resolve_device(args.device),
        model_cfg_base=base_cfg,
        resume_run_dir=args.resume_run_dir,
        init_from_run=args.init_from_run,
        resume_checkpoint=resume_ckpt,
    )
    print(
        f"Done run_id={result.run_id} best_val_acc={result.best_val_acc:.4f} "
        f"@ epoch {result.best_epoch} -> {result.output_dir}"
    )


if __name__ == "__main__":
    main()

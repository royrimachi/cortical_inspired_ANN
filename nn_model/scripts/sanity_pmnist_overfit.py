#!/usr/bin/env python3
"""Single-batch overfit sanity for p-MNIST (PMNISTBioTaskModel defaults)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def main() -> int:
    _ensure_src_on_path()
    from nn_model.challenges.permuted_mnist.dataset import build_permutation, make_dataloaders
    from nn_model.challenges.permuted_mnist.model import build_pmnist_task_model
    from nn_model.challenges.permuted_mnist.sanity import overfit_single_batch
    from nn_model.challenges.training import apply_plasticity_stage

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=_NN_MODEL_ROOT / "tests/fixtures/toy_blueprint.csv")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pixels-per-step", type=int, default=1)
    p.add_argument("--input-scale", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--target-acc", type=float, default=0.95)
    p.add_argument("--global-gain", type=float, default=0.8)
    p.add_argument("--inh-gain", type=float, default=2.0)
    p.add_argument("--n-per-bin", type=int, default=2)
    p.add_argument("--readout-pool", choices=("last", "mean_full", "mean_tail"), default="last")
    p.add_argument("--h0-std", type=float, default=0.0)
    args = p.parse_args()

    perm = build_permutation(0)
    train_loader, _, _ = make_dataloaders(
        perm=perm,
        pixels_per_step=int(args.pixels_per_step),
        batch_size=int(args.batch_size),
        val_size=100,
        download=True,
    )
    batch = next(iter(train_loader))

    model = build_pmnist_task_model(
        args.csv.expanduser().resolve(),
        n_per_bin=int(args.n_per_bin),
        n_per_bin_mode="uniform",
        global_gain=float(args.global_gain),
        inh_gain=float(args.inh_gain),
        leak_enabled=False,
        pixels_per_step=int(args.pixels_per_step),
        input_scale=float(args.input_scale),
        readout_pool=args.readout_pool,
        seed=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    apply_plasticity_stage(model, "full")

    acc, trace = overfit_single_batch(
        model,
        batch.u,
        batch.labels,
        steps=int(args.steps),
        lr=float(args.lr),
        h0_std=float(args.h0_std),
    )
    print(f"final_acc={acc:.3f} target={args.target_acc} readout={args.readout_pool}")
    passed = acc >= float(args.target_acc)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

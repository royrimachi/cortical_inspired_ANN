#!/usr/bin/env python3
"""Train permuted sequential MNIST (p-MNIST) on BioBlockSparseRNN.

Bio-optimized defaults: ``readout_pool=last``, ``h0_std=0``, thalamic Kaiming init,
optional stage-1 thalamus+head then full recurrence plasticity.

Example::

    cd PartI/nn_model
    conda activate parti_nn
    export PYTHONPATH=src
    python scripts/train_challenge_permuted_mnist.py \\
      --csv tests/fixtures/toy_blueprint.csv \\
      --output-dir runs/pmnist_toy \\
      --max-train-batches 20 --max-val-samples 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def main() -> int:
    _ensure_src_on_path()
    from nn_model.challenges.permuted_mnist.plots import plot_training_csv
    from nn_model.challenges.permuted_mnist.train_loop import PMNISTTrainConfig, train_permuted_mnist
    from nn_model.tau_config import resolve_tau_ms, tau_summary_line

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, required=True, help="Biological blueprint CSV")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mnist-root", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument(
        "--stage1-epochs",
        type=int,
        default=0,
        help="Thalamus+head only (block Theta frozen); 0 skips to full recurrence",
    )
    p.add_argument("--stage2-epochs", type=int, default=20, help="Full plasticity (incl. block Theta)")
    p.add_argument(
        "--plasticity-mode",
        choices=("thalamus_then_recurrence", "full_from_start"),
        default="thalamus_then_recurrence",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-blocks-scale", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--pixels-per-step", type=int, default=1)
    p.add_argument("--input-scale", type=float, default=None, help="Initial gamma_in; preset default if omitted")
    p.add_argument("--no-learnable-gain", action="store_true", help="Fix gamma_in instead of learning it")
    p.add_argument(
        "--dynamics-preset",
        type=str,
        default="pmnist_learning",
        help="pmnist_learning or empty to use CLI gains",
    )
    p.add_argument("--h0-std", type=float, default=0.0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tau-config", type=Path, default=None)
    p.add_argument("--readout-pool", choices=("last", "mean_full", "mean_tail"), default="last")
    p.add_argument("--pool-ms", type=int, default=50)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--n-per-bin", type=int, default=50)
    p.add_argument("--n-per-bin-mode", choices=("uniform", "biological"), default="uniform")
    p.add_argument("--lambda-scale", type=float, default=0.05)
    p.add_argument("--spatial-lambda", type=float, default=250.0)
    p.add_argument("--global-gain", type=float, default=None)
    p.add_argument("--inh-gain", type=float, default=None)
    p.add_argument("--leak", action="store_true")
    p.add_argument("--no-leak", dest="leak", action="store_false")
    p.set_defaults(leak=False)
    p.add_argument("--synapse-mult-cap", type=float, default=1000.0)
    p.add_argument("--init-legacy", action="store_true")
    p.add_argument("--no-fan-in-norm", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--shuffle-seed", type=int, default=12345)
    p.add_argument(
        "--weight-mode",
        choices=("conductance", "masked_residual"),
        default="conductance",
    )
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    preset_name = args.dynamics_preset.strip() if args.dynamics_preset else None
    if preset_name == "":
        preset_name = None

    from nn_model.challenges.permuted_mnist.dynamics import apply_dynamics_preset

    if preset_name:
        dp = apply_dynamics_preset(preset_name)
        global_gain = float(args.global_gain) if args.global_gain is not None else dp.global_gain
        inh_gain = float(args.inh_gain) if args.inh_gain is not None else dp.inh_gain
        input_scale = float(args.input_scale) if args.input_scale is not None else dp.input_scale
    else:
        global_gain = float(args.global_gain) if args.global_gain is not None else 0.8
        inh_gain = float(args.inh_gain) if args.inh_gain is not None else 2.0
        input_scale = float(args.input_scale) if args.input_scale is not None else 0.1

    tau_cfg = args.tau_config.expanduser().resolve() if args.tau_config else None
    if args.leak:
        tp, tv, ts, tvi = resolve_tau_ms(
            tau_config=tau_cfg,
            tau_pc_ms=None,
            tau_pv_ms=None,
            tau_sst_ms=None,
            tau_vip_ms=None,
        )
        print(tau_summary_line(tau_config=tau_cfg, tau_pc_ms=tp, tau_pv_ms=tv, tau_sst_ms=ts, tau_vip_ms=tvi))

    cfg = PMNISTTrainConfig(
        csv_path=args.csv.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        mnist_root=args.mnist_root.expanduser().resolve() if args.mnist_root else None,
        batch_size=int(args.batch_size),
        val_size=int(args.val_size),
        stage1_epochs=int(args.stage1_epochs),
        stage2_epochs=int(args.stage2_epochs),
        plasticity_mode=args.plasticity_mode,
        lr=float(args.lr),
        lr_blocks_scale=float(args.lr_blocks_scale),
        seed=int(args.seed),
        perm_seed=int(args.perm_seed),
        pixels_per_step=int(args.pixels_per_step),
        input_scale=input_scale,
        learnable_input_gain=not bool(args.no_learnable_gain),
        dynamics_preset=preset_name,
        h0_std=float(args.h0_std),
        device=args.device,
        grad_clip=float(args.grad_clip),
        early_stop_patience=int(args.early_stop_patience),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        max_val_samples=args.max_val_samples,
        val_every=int(args.val_every),
        compile_model=bool(args.compile),
        tau_config=tau_cfg,
        readout_pool=args.readout_pool,
        pool_ms=int(args.pool_ms),
        tau=float(args.tau),
        n_per_bin=int(args.n_per_bin),
        n_per_bin_mode=str(args.n_per_bin_mode),
        lambda_scale=float(args.lambda_scale),
        spatial_lambda=float(args.spatial_lambda),
        global_gain=global_gain,
        inh_gain=inh_gain,
        leak_enabled=bool(args.leak),
        synapse_mult_cap=float(args.synapse_mult_cap),
        init_legacy=bool(args.init_legacy),
        fan_in_normalize=not bool(args.no_fan_in_norm),
        presynaptic_shuffle_seed=int(args.shuffle_seed) if args.shuffle else None,
        weight_mode=args.weight_mode,
    )
    print(
        f"p-MNIST: readout={cfg.readout_pool} h0_std={cfg.h0_std} "
        f"plasticity={cfg.plasticity_mode} s1={cfg.stage1_epochs} s2={cfg.stage2_epochs} "
        f"gain_init={cfg.input_scale}"
    )
    result = train_permuted_mnist(cfg)
    print(f"best_val_acc={result['best_val_acc']:.3f} test_acc={result['test_acc']:.3f}")

    if args.plot:
        csv_p = cfg.output_dir / "pmnist_train.csv"
        if csv_p.is_file():
            plot_training_csv(csv_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

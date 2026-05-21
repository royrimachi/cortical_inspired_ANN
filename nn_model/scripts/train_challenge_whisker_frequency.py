#!/usr/bin/env python3
"""Train whisker-frequency discrimination (Phase 4 / 4b ICT challenge).

Example (toy blueprint, short run)::

    cd PartI/nn_model
    conda activate parti_nn
    python scripts/train_challenge_whisker_frequency.py \\
      --csv tests/fixtures/toy_blueprint.csv \\
      --output-dir plots/whisker_toy_run \\
      --n-per-bin-mode uniform --n-per-bin 2 \\
      --stage1-epochs 3 --stage2-epochs 2 --batches-per-epoch 8

Prod bio vs shuffle: see README Phase 4b. Use ``--psychometric`` for Δf sweep (loads best_val_acc.pt).
"""
from __future__ import annotations

import argparse
import csv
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
    from nn_model.challenges.whisker_frequency.plots import plot_psychometric, plot_training_csv
    from nn_model.challenges.whisker_frequency.train_loop import (
        WhiskerTrainConfig,
        build_bio_task_model,
        psychometric_sweep,
        train_whisker_frequency,
    )
    from nn_model.tau_config import resolve_tau_ms, tau_summary_line

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--batches-per-epoch", type=int, default=64)
    p.add_argument("--val-trials", type=int, default=100)
    p.add_argument("--stage1-epochs", type=int, default=30)
    p.add_argument("--stage2-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--h0-std", type=float, default=1e-2)
    p.add_argument("--device", type=str, default=None, help="cuda, cpu, or auto if omitted")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-grad-clip", action="store_true")
    p.add_argument("--early-stop-patience", type=int, default=15, help="0 disables early stopping")
    p.add_argument("--tau-config", type=Path, default=None, help="Membrane tau JSON (or PARTI_TAU_M_JSON)")
    p.add_argument(
        "--readout-pool",
        choices=("last", "mean_full", "mean_tail"),
        default="mean_full",
    )
    p.add_argument("--pool-ms", type=int, default=50)
    p.add_argument("--tau", type=float, default=0.01, help="Blueprint mask threshold (not tau_m)")
    p.add_argument("--n-per-bin", type=int, default=50)
    p.add_argument("--n-per-bin-mode", choices=("uniform", "biological"), default="uniform")
    p.add_argument("--lambda-scale", type=float, default=0.05)
    p.add_argument("--spatial-lambda", type=float, default=250.0)
    p.add_argument("--global-gain", type=float, default=0.1)
    p.add_argument("--inh-gain", type=float, default=40.0)
    p.add_argument("--leak", action="store_true")
    p.add_argument("--no-leak", dest="leak", action="store_false")
    p.set_defaults(leak=True)
    p.add_argument("--synapse-mult-cap", type=float, default=1000.0)
    p.add_argument("--init-legacy", action="store_true")
    p.add_argument("--no-fan-in-norm", action="store_true")
    p.add_argument("--secondary-input-bin", type=int, default=8)
    p.add_argument("--secondary-input-scale", type=float, default=0.125)
    p.add_argument("--input-bin", type=int, default=4)
    p.add_argument("--readout-bin", type=int, default=8)
    p.add_argument("--hz-low", type=float, default=20.0)
    p.add_argument("--hz-high", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--shuffle-seed", type=int, default=12345)
    p.add_argument("--psychometric", action="store_true")
    p.add_argument("--psychometric-batches", type=int, default=50)
    p.add_argument(
        "--f-mid",
        type=float,
        default=None,
        help="Psychometric mid frequency (Hz); default (hz_low+hz_high)/2",
    )
    p.add_argument("--delta-f-list", type=str, default="20,15,10,5,2,1")
    args = p.parse_args()
    f_mid_hz = float(args.f_mid) if args.f_mid is not None else 0.5 * (float(args.hz_low) + float(args.hz_high))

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

    cfg = WhiskerTrainConfig(
        csv_path=args.csv.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        batch_size=int(args.batch_size),
        batches_per_epoch=int(args.batches_per_epoch),
        val_trials=int(args.val_trials),
        stage1_epochs=int(args.stage1_epochs),
        stage2_epochs=int(args.stage2_epochs),
        lr=float(args.lr),
        seed=int(args.seed),
        h0_std=float(args.h0_std),
        device=args.device,
        grad_clip=0.0 if args.no_grad_clip else float(args.grad_clip),
        early_stop_patience=int(args.early_stop_patience),
        tau_config=tau_cfg,
        readout_pool=args.readout_pool,  # type: ignore[arg-type]
        pool_ms=int(args.pool_ms),
        tau=float(args.tau),
        n_per_bin=int(args.n_per_bin),
        n_per_bin_mode=str(args.n_per_bin_mode),
        lambda_scale=float(args.lambda_scale),
        spatial_lambda=float(args.spatial_lambda),
        global_gain=float(args.global_gain),
        inh_gain=float(args.inh_gain),
        leak_enabled=bool(args.leak),
        synapse_mult_cap=float(args.synapse_mult_cap),
        init_legacy=bool(args.init_legacy),
        fan_in_normalize=not bool(args.no_fan_in_norm),
        presynaptic_shuffle_seed=int(args.shuffle_seed) if args.shuffle else None,
        secondary_input_bin=int(args.secondary_input_bin),
        secondary_input_scale=float(args.secondary_input_scale),
        input_bin=int(args.input_bin),
        readout_bin=int(args.readout_bin),
        hz_low=float(args.hz_low),
        hz_high=float(args.hz_high),
        steps=int(args.steps),
    )
    out = train_whisker_frequency(cfg)
    plot_training_csv(Path(out["csv"]), cfg.output_dir / "whisker_freq_train.png")
    print(f"wrote {out['csv']}")
    print(f"wrote {cfg.output_dir / 'whisker_freq_train.png'}")
    print(f"best_val_acc={out.get('best_val_acc', 'n/a')} device={out.get('device')}")

    if args.psychometric:
        model = out["model"]
        best = cfg.output_dir / "best_val_acc.pt"
        if best.is_file():
            model.load_state_dict(
                torch.load(best, map_location=next(model.parameters()).device, weights_only=True)
            )
            print(f"psychometric: loaded {best}")
        else:
            print("psychometric: best_val_acc.pt missing, using final weights")

        deltas = [float(x.strip()) for x in str(args.delta_f_list).split(",") if x.strip()]
        pts = psychometric_sweep(
            model,
            f_mid_hz=f_mid_hz,
            delta_hz_list=deltas,
            n_eval_batches=int(args.psychometric_batches),
            batch_size=min(32, int(args.batch_size)),
            base_seed=int(args.seed) + 99,
            dt_ms=cfg.dt_ms,
            steps=int(args.steps),
            h0_std=float(cfg.h0_std),
        )
        pc = cfg.output_dir / "whisker_freq_psychometric.png"
        plot_psychometric(pts, pc, title="Psychometric (accuracy vs Δf)")
        csv_p = cfg.output_dir / "whisker_freq_psychometric.csv"
        with csv_p.open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["delta_f_hz", "accuracy"])
            for d, a in pts:
                w.writerow([d, a])
        print(f"wrote {pc}")
        print(f"wrote {csv_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

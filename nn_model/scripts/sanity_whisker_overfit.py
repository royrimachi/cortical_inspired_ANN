#!/usr/bin/env python3
"""G1 / S1: overfit one fixed batch (true memorization, not one-batch-per-epoch).

Uses the same ``WhiskerTrainConfig`` + ``build_bio_task_model`` path as full training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
TOY = _NN_MODEL_ROOT / "tests" / "fixtures" / "toy_blueprint.csv"
PROD = _NN_MODEL_ROOT.parent / "brain_data_extraction" / "data" / "generated" / "prod-run" / "biological_blueprint.csv"


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def main() -> int:
    _ensure_src_on_path()
    from nn_model.challenges.whisker_frequency.sanity import make_fixed_batch, overfit_single_batch
    from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator
    from nn_model.challenges.whisker_frequency.train_loop import WhiskerTrainConfig, build_bio_task_model
    from nn_model.challenges.whisker_frequency.trainer import resolve_device

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=TOY)
    p.add_argument("--output-dir", type=Path, default=None, help="Save fixed_batch.pt and summary here")
    p.add_argument("--hz-low", type=float, default=10.0)
    p.add_argument("--hz-high", type=float, default=50.0)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--target-acc", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1e-1)
    p.add_argument("--h0-std", type=float, default=1e-2)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-grad-clip", action="store_true")
    p.add_argument("--readout-only", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save-batch", type=Path, default=None)
    p.add_argument("--load-batch", type=Path, default=None)
    # RNN factory (mirror train CLI)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--n-per-bin", type=int, default=50)
    p.add_argument("--n-per-bin-mode", choices=("uniform", "biological"), default="uniform")
    p.add_argument("--lambda-scale", type=float, default=0.05)
    p.add_argument("--max-total-neurons", type=int, default=2000)
    p.add_argument("--spatial-lambda", type=float, default=250.0)
    p.add_argument("--global-gain", type=float, default=1.0)
    p.add_argument("--inh-gain", type=float, default=1.0)
    p.add_argument("--leak", action="store_true")
    p.add_argument("--no-leak", dest="leak", action="store_false")
    p.set_defaults(leak=False)
    p.add_argument("--tau-config", type=Path, default=None)
    p.add_argument("--synapse-mult-cap", type=float, default=1000.0)
    p.add_argument("--init-legacy", action="store_true")
    p.add_argument("--no-fan-in-norm", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--shuffle-seed", type=int, default=12345)
    p.add_argument(
        "--readout-pool",
        choices=("last", "mean_full", "mean_tail"),
        default="mean_full",
    )
    p.add_argument("--pool-ms", type=int, default=50)
    args = p.parse_args()

    import torch

    out_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (_NN_MODEL_ROOT / "runs" / "overfit_sanity").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    tau_cfg = args.tau_config.expanduser().resolve() if args.tau_config else None
    cfg = WhiskerTrainConfig(
        csv_path=args.csv.expanduser().resolve(),
        output_dir=out_dir,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        h0_std=float(args.h0_std),
        lr=float(args.lr),
        tau_config=tau_cfg,
        readout_pool=args.readout_pool,  # type: ignore[arg-type]
        pool_ms=int(args.pool_ms),
        tau=float(args.tau),
        n_per_bin=int(args.n_per_bin),
        n_per_bin_mode=str(args.n_per_bin_mode),
        lambda_scale=float(args.lambda_scale),
        max_total_neurons=int(args.max_total_neurons),
        spatial_lambda=float(args.spatial_lambda),
        global_gain=float(args.global_gain),
        inh_gain=float(args.inh_gain),
        leak_enabled=bool(args.leak),
        synapse_mult_cap=float(args.synapse_mult_cap),
        init_legacy=bool(args.init_legacy),
        fan_in_normalize=not bool(args.no_fan_in_norm),
        presynaptic_shuffle_seed=int(args.shuffle_seed) if args.shuffle else None,
        hz_low=float(args.hz_low),
        hz_high=float(args.hz_high),
        steps=int(args.steps),
    )

    device = resolve_device(args.device)
    dtype = torch.float32
    print(f"device={device} csv={cfg.csv_path}")
    model = build_bio_task_model(cfg).to(device=device, dtype=dtype)
    n_total = model.rnn.linear.n_total
    print(f"n_total={n_total} readout_pool={cfg.readout_pool} leak={cfg.leak_enabled} inh_gain={cfg.inh_gain} global_gain={cfg.global_gain}")

    gen = StimulusGenerator(
        StimulusConfig(hz_class0=cfg.hz_low, hz_class1=cfg.hz_high, dt_ms=cfg.dt_ms, steps=cfg.steps)
    )

    batch_path = args.load_batch or args.save_batch or (out_dir / "fixed_batch.pt")
    if args.load_batch is not None and Path(args.load_batch).is_file():
        blob = torch.load(batch_path, map_location=device, weights_only=True)
        u, labels = blob["u"], blob["labels"]
        print(f"loaded batch from {batch_path}")
    else:
        u, labels = make_fixed_batch(
            gen, batch_size=int(args.batch_size), seed=int(args.seed), device=device, dtype=dtype
        )
        if args.save_batch is not None or args.output_dir is not None:
            torch.save({"u": u, "labels": labels, "seed": int(args.seed)}, batch_path)
            print(f"saved batch to {batch_path}")

    mode = "readout_only" if args.readout_only else "full_rnn"
    print(f"overfit_{mode}: batch_size={u.shape[0]} max_steps={args.max_steps} target_acc={args.target_acc}")
    ok, acc, steps = overfit_single_batch(
        model,
        gen,
        u=u,
        labels=labels,
        max_steps=int(args.max_steps),
        lr=float(args.lr),
        readout_only=bool(args.readout_only),
        h0_std=float(cfg.h0_std),
        device=device,
        dtype=dtype,
        target_acc=float(args.target_acc),
        log_every=int(args.log_every),
        grad_clip=0.0 if args.no_grad_clip else float(args.grad_clip),
    )
    summary = f"overfit_{mode}: ok={ok} acc={acc:.4f} steps={steps}/{args.max_steps}\n"
    print(summary.strip())
    (out_dir / "overfit_summary.txt").write_text(summary, encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

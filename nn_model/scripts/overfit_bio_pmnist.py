#!/usr/bin/env python3
"""Single-batch overfit sanity for PMNISTBioModel (V2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _artifacts_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for rel in ("../cortical_v2_prep/artifacts", "../../cortical_v2_prep/artifacts"):
        p = (_NN_MODEL_ROOT / rel).resolve()
        if (p / "topology.pt").is_file():
            return p
    raise FileNotFoundError("cortical_v2_prep artifacts not found; pass --artifacts-dir")


def _run_overfit(
    *,
    pixels_per_step: int,
    artifacts_dir: Path,
    batch_size: int,
    steps: int,
    lr: float,
    weight_decay: float,
    lambda_r: float,
    lambda_z: float,
    lambda_h: float,
    grad_clip_max: float,
    target_acc: float,
    device: torch.device,
) -> dict[str, object]:
    from nn_model_biological.common.data import load_pmnist_cache
    from nn_model_biological.common.device import batch_to_device, seed_all
    from nn_model_biological.common.task_model import PMNISTBioModel
    from nn_model_biological.config import BioCellConfig, BioModelConfig

    cache_path = artifacts_dir / f"pmnist_cache_p{pixels_per_step}.pt"
    if not cache_path.is_file():
        return {
            "p": pixels_per_step,
            "error": f"missing {cache_path}",
        }

    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cell_cfg = BioCellConfig(
        artifacts_dir=artifacts_dir,
        lambda_r=lambda_r,
        lambda_z=lambda_z,
        lambda_h=lambda_h,
    )
    cfg = BioModelConfig(
        cell=cell_cfg,
        input_dim=cache.input_dim,
        pixels_per_step=cache.pixels_per_step,
        cache_path=cache_path,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip_max=grad_clip_max,
        batch_size=batch_size,
    )
    seed_all(0)
    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device=device)
    u, y = batch_to_device(
        cache.train_u[:batch_size],
        cache.train_y[:batch_size],
        device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    loss_finite = True
    final_acc = 0.0
    final_loss = float("nan")
    max_h = 0.0

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(u)
        with torch.no_grad():
            h_probe = model.initial_state(int(u.shape[0]), device=device)
            drives = model.thalamus(u)
            for t in range(drives.shape[1]):
                h_probe = model.cell(h_probe, drives[:, t, :])
            max_h = max(max_h, float(h_probe.abs().max().item()))

        loss = crit(logits, y)
        if not torch.isfinite(loss):
            loss_finite = False
            break
        loss.backward()
        if grad_clip_max > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max)
        opt.step()
        model.thalamus.clamp_masked_weights()
        final_loss = float(loss.item())
        final_acc = float((logits.argmax(1) == y).float().mean().item())

    T = cache.seq_len
    D = cache.input_dim
    passed = loss_finite and final_acc >= target_acc
    return {
        "p": pixels_per_step,
        "T": T,
        "D": D,
        "loss_finite": loss_finite,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "max_h": max_h,
        "passed": passed,
    }


def run_gatekeeper(
    *,
    artifacts_dir: Path,
    device: torch.device | str | None = None,
    steps: int | None = None,
    target_acc: float | None = None,
    lr: float | None = None,
) -> dict[str, object]:
    _ensure_src_on_path()
    from nn_model_biological.common.experiment import GATE_STEPS
    from nn_model_biological.common.experiment import run_gatekeeper as _gate

    return _gate(
        artifacts_dir=artifacts_dir,
        device=device,
        max_steps=steps if steps is not None else GATE_STEPS,
        target_acc=target_acc if target_acc is not None else 0.95,
        lr=lr,
    )


def main() -> int:
    _ensure_src_on_path()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--pixels-per-step", type=int, default=16)
    p.add_argument(
        "--compare-p",
        type=str,
        default=None,
        help="Comma-separated chunk sizes, e.g. 4,16,28",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=2000, help="Max optimization steps")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lambda-r", type=float, default=1.0)
    p.add_argument("--lambda-z", type=float, default=1.0)
    p.add_argument("--lambda-h", type=float, default=1.0)
    p.add_argument("--grad-clip-max", type=float, default=0.0)
    p.add_argument("--target-acc", type=float, default=0.95)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    art = _artifacts_dir(args.artifacts_dir)
    device = torch.device(args.device)

    if args.compare_p is None and args.pixels_per_step == 16:
        gate = run_gatekeeper(
            artifacts_dir=art,
            device=device,
            steps=args.steps,
            target_acc=args.target_acc,
            lr=args.lr,
        )
        if gate.get("error"):
            print(f"ERROR: {gate['error']}")
            return 1
        finite_s = "yes" if gate.get("loss_finite") else "no"
        print(f"{'p':>4} {'T':>4} {'D':>4} {'finite':>7} {'loss':>10} {'acc':>8} {'PASS':>5}")
        print("-" * 50)
        loss_s = f"{float(gate['final_loss']):.4f}" if gate.get("loss_finite") else "nan"
        print(
            f"{gate.get('p', ''):>4} {gate.get('T', ''):>4} {gate.get('D', ''):>4} "
            f"{finite_s:>7} {loss_s:>10} {float(gate.get('final_acc', 0)):8.3f} "
            f"{'yes' if gate.get('passed') else 'no':>5}"
        )
        return 0 if gate.get("passed") else 1

    ps = (
        [int(x.strip()) for x in args.compare_p.split(",")]
        if args.compare_p
        else [int(args.pixels_per_step)]
    )

    print(
        f"{'p':>4} {'T':>4} {'D':>4} {'finite':>7} {'loss':>10} {'acc':>8} "
        f"{'max|h|':>10} {'PASS':>5}"
    )
    print("-" * 60)
    all_pass = True
    for pval in ps:
        r = _run_overfit(
            pixels_per_step=pval,
            artifacts_dir=art,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_r=args.lambda_r,
            lambda_z=args.lambda_z,
            lambda_h=args.lambda_h,
            grad_clip_max=args.grad_clip_max,
            target_acc=args.target_acc,
            device=device,
        )
        if "error" in r:
            print(f"{pval:4d}  —    —   ERROR  {r['error']}")
            all_pass = False
            continue
        passed = bool(r["passed"])
        all_pass = all_pass and passed
        finite_s = "yes" if r["loss_finite"] else "no"
        loss_s = f"{r['final_loss']:.4f}" if r["loss_finite"] else "nan"
        print(
            f"{r['p']:4d} {r['T']:4d} {r['D']:4d} {finite_s:>7} {loss_s:>10} "
            f"{r['final_acc']:8.3f} {r['max_h']:10.3f} {'yes' if passed else 'no':>5}"
        )

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

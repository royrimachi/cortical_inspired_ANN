#!/usr/bin/env python3
"""Sweep Elman (RNN-bio PC) gatekeeper at p=16 (T=49) and p=28 (T=28).

Shorter T at p=28 often improves single-batch overfit for ungated Elman (BPTT span).
Writes CSV summary under runs/elman_gatekeeper_sweep/.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src() -> None:
    src = str((_NN_MODEL_ROOT / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def main() -> int:
    _ensure_src()
    from nn_model_biological.common.device import resolve_device
    from nn_model_biological.common.experiment import run_gatekeeper

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--target-acc",
        type=float,
        default=0.90,
        help="Strict overfit target (Elman grid default is 0.25 in run_gatekeeper)",
    )
    p.add_argument(
        "--pixels-per-step",
        type=str,
        default="16,28",
        help="Comma-separated p values to try (default: 16,28)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "elman_gatekeeper_sweep",
    )
    args = p.parse_args()

    art = args.artifacts_dir.expanduser().resolve()
    dev = resolve_device(args.device)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sweep_results.csv"

    trials: list[dict] = []
    p_values = [int(x.strip()) for x in args.pixels_per_step.split(",") if x.strip()]

    base_configs = [
        {"lr": 0.03, "grad_clip_max": 0.0, "max_steps": 4000},
        {"lr": 0.05, "grad_clip_max": 0.0, "max_steps": 4000},
        {"lr": 0.05, "grad_clip_max": 10.0, "max_steps": 4000},
        {"lr": 0.08, "grad_clip_max": 0.0, "max_steps": 6000},
    ]

    for p_gate in p_values:
        for i, kw in enumerate(base_configs):
            label = f"p{p_gate}_trial{i}"
            print(f"\n{'=' * 72}\n  {label}  {kw}\n{'=' * 72}")
            r = run_gatekeeper(
                artifacts_dir=art,
                cell_type="rnn_bio",
                target_acc=float(args.target_acc),
                device=dev,
                pixels_per_step=p_gate,
                **kw,
            )
            row = {
                "trial": label,
                "p": p_gate,
                "T": r.get("T", ""),
                "lr": kw["lr"],
                "grad_clip_max": kw["grad_clip_max"],
                "max_steps": kw["max_steps"],
                "passed": bool(r.get("passed")),
                "final_acc": r.get("final_acc", ""),
                "final_loss": r.get("final_loss", ""),
                "steps_used": r.get("steps_used", ""),
                "error": r.get("error", ""),
            }
            trials.append(row)

    fields = list(trials[0].keys()) if trials else []
    with csv_path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(trials)

    print(f"\nWrote {csv_path}")
    passed = [t for t in trials if t.get("passed")]
    if passed:
        best = max(passed, key=lambda t: float(t["final_acc"]))
        print(f"Best PASS: {best['trial']} acc={best['final_acc']} p={best['p']}")
        return 0
    print("No trial passed strict target.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

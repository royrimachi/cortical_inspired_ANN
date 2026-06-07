#!/usr/bin/env python3
"""Sweep Elman (RNN-bio PC) gatekeeper at p=16 (T=49) and p=28 (T=28).

Each run writes under ``runs/elman_gatekeeper_sweep/<tag>/`` so sweeps do not
overwrite prior results. Use ``--grid p16`` for the extended p=16 LR/step search.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]

GRID_DEFAULT: list[dict[str, float | int]] = [
    {"lr": 0.03, "grad_clip_max": 0.0, "max_steps": 4000},
    {"lr": 0.05, "grad_clip_max": 0.0, "max_steps": 4000},
    {"lr": 0.05, "grad_clip_max": 10.0, "max_steps": 4000},
    {"lr": 0.08, "grad_clip_max": 0.0, "max_steps": 6000},
]

GRID_P16: list[dict[str, float | int]] = [
    {"lr": 0.05, "grad_clip_max": 0.0, "max_steps": 8000},
    {"lr": 0.08, "grad_clip_max": 0.0, "max_steps": 8000},
    {"lr": 0.10, "grad_clip_max": 0.0, "max_steps": 8000},
    {"lr": 0.05, "grad_clip_max": 0.0, "max_steps": 12000},
    {"lr": 0.08, "grad_clip_max": 0.0, "max_steps": 12000},
    {"lr": 0.12, "grad_clip_max": 0.0, "max_steps": 10000},
]

GRID_P28: list[dict[str, float | int]] = [
    {"lr": 0.03, "grad_clip_max": 0.0, "max_steps": 4000},
    {"lr": 0.05, "grad_clip_max": 0.0, "max_steps": 4000},
    {"lr": 0.08, "grad_clip_max": 0.0, "max_steps": 6000},
]


def _ensure_src() -> None:
    src = str((_NN_MODEL_ROOT / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def resolve_tag(tag: str | None) -> str:
    if tag and str(tag).strip():
        return str(tag).strip()
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def resolve_run_dir(out_dir: Path, tag: str) -> Path:
    return out_dir.expanduser().resolve() / tag


def trial_grid(name: str) -> list[dict[str, float | int]]:
    key = name.strip().lower()
    if key == "p16":
        return list(GRID_P16)
    if key == "p28":
        return list(GRID_P28)
    if key == "default":
        return list(GRID_DEFAULT)
    raise ValueError(f"unknown grid {name!r}; use default, p16, or p28")


def _git_revision() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_NN_MODEL_ROOT.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def write_run_meta(
    run_dir: Path,
    *,
    tag: str,
    artifacts_dir: Path,
    device: str,
    target_acc: float,
    pixels_per_step: str,
    grid: str,
) -> None:
    meta = {
        "tag": tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": str(artifacts_dir),
        "device": device,
        "target_acc": target_acc,
        "pixels_per_step": pixels_per_step,
        "grid": grid,
        "git_revision": _git_revision(),
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def main() -> int:
    # When stdout is redirected (nohup), default block buffering hides progress until flush.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
            sys.stderr.reconfigure(line_buffering=True)
        except (ValueError, OSError):
            pass
    _ensure_src()
    from nn_model_biological.common.device import resolve_device
    from nn_model_biological.common.experiment import run_gatekeeper

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--artifacts-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--target-acc",
        type=float,
        default=0.90,
        help=(
            "Stop when single-batch accuracy reaches this value. "
            "run_gatekeeper alone defaults Elman to 0.25 if target_acc is omitted."
        ),
    )
    p.add_argument(
        "--pixels-per-step",
        type=str,
        default="16,28",
        help="Comma-separated p values to try (default: 16,28)",
    )
    p.add_argument(
        "--grid",
        type=str,
        default="default",
        choices=("default", "p16", "p28"),
        help="Trial hyperparameter grid (p16 = extended LR/steps for T=49)",
    )
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Subdirectory name under --out-dir (default: UTC timestamp)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "elman_gatekeeper_sweep",
    )
    p.add_argument(
        "--also-write-latest",
        action="store_true",
        help="Copy sweep_results.csv to out_dir/latest_<tag>.csv after run",
    )
    args = p.parse_args()

    tag = resolve_tag(args.tag)
    art = args.artifacts_dir.expanduser().resolve()
    dev = resolve_device(args.device)
    run_dir = resolve_run_dir(args.out_dir, tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "sweep_results.csv"

    write_run_meta(
        run_dir,
        tag=tag,
        artifacts_dir=art,
        device=str(args.device),
        target_acc=float(args.target_acc),
        pixels_per_step=str(args.pixels_per_step),
        grid=str(args.grid),
    )

    base_configs = trial_grid(args.grid)
    trials: list[dict[str, Any]] = []
    p_values = [int(x.strip()) for x in args.pixels_per_step.split(",") if x.strip()]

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
                lr=float(kw["lr"]),
                grad_clip_max=float(kw["grad_clip_max"]),
                max_steps=int(kw["max_steps"]),
            )
            trace_path = run_dir / f"{label}.json"
            trace_payload = {
                "trial": label,
                "config": kw,
                "result": {k: v for k, v in r.items() if k != "acc_trace_tail"},
                "acc_trace_tail": r.get("acc_trace_tail", []),
            }
            trace_path.write_text(
                json.dumps(trace_payload, indent=2), encoding="utf-8"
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
                "elapsed_s": r.get("elapsed_s", ""),
                "error": r.get("error", ""),
                "trace_json": str(trace_path.name),
            }
            trials.append(row)

    fields = list(trials[0].keys()) if trials else []
    with csv_path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(trials)

    print(f"\nWrote {csv_path}")
    if args.also_write_latest:
        latest = args.out_dir.expanduser().resolve() / f"latest_{tag}.csv"
        latest.write_bytes(csv_path.read_bytes())
        print(f"Copied -> {latest}")

    passed = [t for t in trials if t.get("passed")]
    if passed:
        best = max(passed, key=lambda t: float(t["final_acc"]))
        print(f"Best PASS: {best['trial']} acc={best['final_acc']} p={best['p']}")
        return 0
    print("No trial passed target.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

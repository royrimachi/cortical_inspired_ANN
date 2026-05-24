#!/usr/bin/env python3
"""Gatekeeper sweep: GRU-bio vs RNN-bio PC vs RNN-bio full at p=16 and p=28.

Writes under ``runs/elman_gatekeeper_sweep/<tag>/`` (or ``--out-dir``) with per-trial
JSON named ``{cell_type}_p{p}_trial{i}.json`` and a combined ``sweep_results.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from gatekeeper_elman_sweep import (  # noqa: E402
    GRID_DEFAULT,
    GRID_P16,
    GRID_P28,
    _ensure_src,
    _git_revision,
    resolve_run_dir,
    resolve_tag,
)

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]

_CELL_TYPES_DEFAULT = ("gru_bio", "rnn_bio", "rnn_bio_full")


def grid_for(cell_type: str, p_gate: int) -> list[dict[str, float | int]]:
    ct = cell_type.strip().lower()
    if ct == "gru_bio":
        return list(GRID_DEFAULT)
    if ct in ("rnn_bio", "rnn_bio_full"):
        return list(GRID_P16) if p_gate == 16 else list(GRID_P28)
    raise ValueError(f"unknown cell_type {cell_type!r}")


def _configure_stdio_line_buffering() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
            sys.stderr.reconfigure(line_buffering=True)
        except (ValueError, OSError):
            pass


def main() -> int:
    _configure_stdio_line_buffering()
    _ensure_src()
    from datetime import datetime, timezone

    from nn_model_biological.common.device import resolve_device
    from nn_model_biological.common.experiment import run_gatekeeper
    from nn_model_biological.config import normalize_cell_type

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--target-acc", type=float, default=0.90)
    p.add_argument(
        "--pixels-per-step",
        type=str,
        default="16,28",
        help="Comma-separated p values (default: 16,28)",
    )
    p.add_argument(
        "--cell-types",
        type=str,
        default=",".join(_CELL_TYPES_DEFAULT),
        help="Comma-separated: gru_bio,rnn_bio,rnn_bio_full",
    )
    p.add_argument("--tag", type=str, default=None)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "elman_gatekeeper_sweep",
    )
    args = p.parse_args()

    tag = resolve_tag(args.tag)
    art = args.artifacts_dir.expanduser().resolve()
    dev = resolve_device(args.device)
    run_dir = resolve_run_dir(args.out_dir, tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "sweep_results.csv"

    cell_types = [
        normalize_cell_type(x.strip())
        for x in args.cell_types.split(",")
        if x.strip()
    ]
    p_values = [int(x.strip()) for x in args.pixels_per_step.split(",") if x.strip()]

    meta = {
        "tag": tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": str(art),
        "device": str(args.device),
        "target_acc": float(args.target_acc),
        "pixels_per_step": str(args.pixels_per_step),
        "cell_types": list(cell_types),
        "git_revision": _git_revision(),
        "script": "gatekeeper_bio_compare.py",
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    trials: list[dict[str, Any]] = []
    for ct in cell_types:
        for p_gate in p_values:
            configs = grid_for(ct, p_gate)
            for i, kw in enumerate(configs):
                label = f"{ct}_p{p_gate}_trial{i}"
                print(f"\n{'=' * 72}\n  {label}  {kw}\n{'=' * 72}")
                r = run_gatekeeper(
                    artifacts_dir=art,
                    cell_type=ct,
                    target_acc=float(args.target_acc),
                    device=dev,
                    pixels_per_step=p_gate,
                    lr=float(kw["lr"]),
                    grad_clip_max=float(kw["grad_clip_max"]),
                    max_steps=int(kw["max_steps"]),
                )
                trace_path = run_dir / f"{label}.json"
                trace_payload = {
                    "cell_type": ct,
                    "trial": label,
                    "config": kw,
                    "result": {k: v for k, v in r.items() if k != "acc_trace_tail"},
                    "acc_trace_tail": r.get("acc_trace_tail", []),
                }
                trace_path.write_text(
                    json.dumps(trace_payload, indent=2), encoding="utf-8"
                )
                trials.append(
                    {
                        "cell_type": ct,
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
                )

    fields = list(trials[0].keys()) if trials else []
    with csv_path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(trials)

    print(f"\nWrote {csv_path}")
    for ct in cell_types:
        subset = [t for t in trials if t["cell_type"] == ct and t.get("passed")]
        if subset:
            best = max(subset, key=lambda t: float(t["final_acc"]))
            print(f"  {ct}: PASS {best['trial']} acc={best['final_acc']} p={best['p']}")
        else:
            print(f"  {ct}: no PASS at target {args.target_acc}")

    all_passed = all(
        any(t["cell_type"] == ct and t.get("passed") for t in trials)
        for ct in cell_types
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

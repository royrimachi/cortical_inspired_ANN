#!/usr/bin/env python3
"""Run bio vs artificial benchmark suite from YAML protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src() -> None:
    sys.path.insert(0, str((_NN_MODEL_ROOT / "src").resolve()))


def _latest_suite_with_manifest(suite_id: str) -> Path | None:
    root = _NN_MODEL_ROOT / "runs" / "benchmark"
    if not root.is_dir():
        return None
    candidates = sorted(root.glob(f"{suite_id}_*"), reverse=True)
    for c in candidates:
        if (c / "manifest.json").is_file():
            return c
    return None


def main() -> int:
    _ensure_src()
    from nn_model.benchmark.eval_suite import run_eval_suite
    from nn_model.benchmark.protocol import load_protocol
    from nn_model.benchmark.report import build_report
    from nn_model.benchmark.train_suite import run_train_suite, suite_output_root

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument(
        "--phase",
        type=str,
        default="train,eval,report",
        help="Comma-separated: train,eval,report",
    )
    p.add_argument("--suite-dir", type=Path, default=None)
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override protocol device (e.g. cuda, cpu); default from YAML",
    )
    p.add_argument("--max-eval-batches", type=int, default=None)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    args = p.parse_args()

    protocol_path = args.protocol.expanduser().resolve()
    if not protocol_path.is_file():
        protocol_path = _NN_MODEL_ROOT / "benchmark" / "configs" / args.protocol.name
    protocol = load_protocol(protocol_path)
    if args.device is not None:
        protocol.device = args.device
    if args.max_train_batches is not None:
        protocol.max_train_batches = args.max_train_batches
    if args.max_val_batches is not None:
        protocol.max_val_batches = args.max_val_batches

    phases = [x.strip() for x in args.phase.split(",") if x.strip()]
    suite_dir = args.suite_dir

    if "train" in phases and protocol.train_families:
        suite_dir = Path(suite_dir or suite_output_root(protocol))
        run_train_suite(protocol, suite_dir=suite_dir)
    elif suite_dir is None:
        suite_dir = _latest_suite_with_manifest(protocol.suite_id)
        if suite_dir is None:
            from nn_model.benchmark.refs import load_refs, resolve_cortical_ref

            refs = load_refs()
            cortical = resolve_cortical_ref(protocol.cortical_ref_key, refs)
            suite_dir = suite_output_root(protocol)
            suite_dir.mkdir(parents=True, exist_ok=True)
            manifest = {
                "suite_id": protocol.suite_id,
                "pixels_per_step": protocol.pixels_per_step,
                "cortical_ref": str(cortical),
                "family_runs": {
                    "cortical": str(cortical),
                    "gru": str(_NN_MODEL_ROOT / "runs" / "artificial_gru"),
                },
            }
            (suite_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            print(f"WARNING: using minimal manifest at {suite_dir}")

    if suite_dir is None:
        print("ERROR: no suite_dir; run train phase first", file=sys.stderr)
        return 1

    suite_dir = Path(suite_dir).resolve()

    if "eval" in phases:
        run_eval_suite(suite_dir, protocol, max_batches=args.max_eval_batches)

    if "report" in phases:
        path = build_report(suite_dir, protocol)
        print(f"Report -> {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

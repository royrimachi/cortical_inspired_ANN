#!/usr/bin/env python3
"""Run test eval for all ok runs in a thesis grid_summary.csv."""

from __future__ import annotations

import argparse
import csv
import json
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
    from nn_model_biological.common.eval import evaluate_test_split, load_model_from_run

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs-root",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "v2_grid_thesis_night",
    )
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    summary_path = args.runs_root / "grid_summary.csv"
    if not summary_path.is_file():
        print(f"ERROR: missing {summary_path}", file=sys.stderr)
        return 1

    out_path = args.runs_root / "grid_test_eval.json"
    results: list[dict[str, object]] = []

    with summary_path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("status") != "ok":
                continue
            run_dir = Path(str(row.get("output_dir", ""))).expanduser()
            if not run_dir.is_dir():
                print(f"SKIP {row.get('run_id')}: missing {run_dir}", file=sys.stderr)
                continue
            run_id = row.get("run_id", run_dir.name)
            print(f"Evaluating {run_id} -> {run_dir}")
            try:
                model, cfg, dev, cache, _perm, meta = load_model_from_run(
                    run_dir, device=args.device
                )
                metrics = evaluate_test_split(
                    model,
                    cache,
                    device=dev,
                    batch_size=args.batch_size,
                )
                test_loss = float(metrics["test_loss"])
                test_acc = float(metrics["test_acc"])
                entry = {
                    "run_id": run_id,
                    "output_dir": str(run_dir),
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                    "best_val_acc": meta.get("best_val_acc"),
                    "best_epoch": meta.get("best_epoch"),
                    "stop_reason": meta.get("stop_reason"),
                }
                results.append(entry)
                print(f"  test_acc={test_acc:.4f} test_loss={test_loss:.4f}")
            except Exception as exc:
                print(f"  FAILED: {exc}", file=sys.stderr)
                results.append(
                    {
                        "run_id": run_id,
                        "output_dir": str(run_dir),
                        "error": str(exc),
                    }
                )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} ({len(results)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

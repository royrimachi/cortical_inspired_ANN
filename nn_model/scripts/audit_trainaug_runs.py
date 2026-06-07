#!/usr/bin/env python3
"""Audit trainaug p28 runs vs canonical baselines (coherence + summary table)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "lib"))

import pandas as pd

import tfg_compare as tc  # noqa: E402

UNDERPERFORM_VAL = 0.85
GRU_BIO_NOISE_ID = "gru_bio_H512_p28_trainaug_noise020"


def _check_files(run_dir: Path) -> list[str]:
    errs: list[str] = []
    for name in ("config.json", "metrics.csv", "best_model.pt", "best_meta.json"):
        if not (run_dir / name).is_file():
            errs.append(f"missing {name}")
    return errs


def _train_val_gap(run_dir: Path) -> float | None:
    df = pd.read_csv(run_dir / "metrics.csv")
    if df.empty:
        return None
    last = df.iloc[-1]
    ta = last.get("train_acc")
    va = last.get("val_acc")
    if pd.isna(ta) or pd.isna(va):
        return None
    return float(ta) - float(va)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit trainaug H512 p28 grid.")
    p.add_argument("--eval-test", action="store_true", help="Run clean test eval (slow)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    paths = tc.init_paths()
    cmp_df = tc.trainaug_comparison_table(paths, eval_test=args.eval_test, device=args.device)
    errors: list[str] = []
    warnings: list[str] = []

    print("# Trainaug H512 p28 audit\n")
    print("## Summary\n")
    display_cols = [
        "family",
        "paradigm",
        "condition",
        "run_id",
        "val_acc",
        "test_acc",
        "delta_val_vs_baseline",
        "best_epoch",
        "train_val_gap_last",
        "train_augment",
    ]
    tbl = cmp_df[display_cols]
    try:
        print(tbl.to_markdown(index=False))
    except ImportError:
        print(tbl.to_string(index=False))
    print()

    for _, row in cmp_df.iterrows():
        rid = str(row["run_id"])
        run_dir = Path(str(row["run_dir"]))
        file_errs = _check_files(run_dir)
        if file_errs:
            errors.append(f"{rid}: {'; '.join(file_errs)}")

        cfg = tc.load_json(run_dir / "config.json")
        cache = str(cfg.get("cache_path", ""))
        if "pmnist_cache_p28" not in cache:
            errors.append(f"{rid}: unexpected cache_path {cache}")

        ta = cfg.get("train_augment")
        cond = str(row["condition"])
        if cond == "baseline" and ta is not None:
            errors.append(f"{rid}: baseline should not have train_augment")
        if cond in ("noise", "drop") and not ta:
            errors.append(f"{rid}: missing train_augment in config")

        if rid == GRU_BIO_NOISE_ID and float(row["val_acc"]) < UNDERPERFORM_VAL:
            warnings.append(
                f"{rid}: UNDERPERFORM val={row['val_acc']:.4f} < {UNDERPERFORM_VAL} "
                "(strong train noise failed for bio GRU; expected negative result)"
            )

    if warnings:
        print("## Warnings\n")
        for w in warnings:
            print(f"- {w}")
        print()

    if errors:
        print("## Errors\n")
        for e in errors:
            print(f"- {e}")
        print()
        return 1

    print("## Status\n")
    print("All coherence checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

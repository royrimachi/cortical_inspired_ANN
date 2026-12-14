#!/usr/bin/env python3
"""Compare cortical vs artificial baselines (2-way legacy or 3-way benchmark suite)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    sys.path.insert(0, str((_NN_MODEL_ROOT / "src").resolve()))


def _load_metrics(run_dir: Path) -> dict:
    import pandas as pd

    df = pd.read_csv(run_dir / "metrics.csv", na_values=["", "nan"])
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best_row = df.loc[df["val_acc"].astype(float).idxmax()]
    return {
        "best_val_acc": float(cfg.get("best_val_acc", best_row["val_acc"])),
        "best_epoch": int(cfg.get("best_epoch", best_row["epoch"])),
        "cfg": cfg,
    }


def _print_ab_ledger(manifest: dict) -> None:
    print("\n| Family | A (trainable) | B (gradient-active) | A−B |")
    print("|---|---:|---:|---:|")
    ref = manifest.get("param_ledger_reference") or {}
    if ref:
        a, b = ref.get("trainable_A"), ref.get("gradient_active_B")
        print(f"| cortical | {a:,} | {b:,} | {ref.get('A_minus_B', (a or 0) - (b or 0)):,} |")
    for fam, led in (manifest.get("param_ledger_baselines") or {}).items():
        a, b = led.get("trainable_A"), led.get("gradient_active_B")
        delta = led.get("param_match_delta", "")
        extra = f" (ΔA={delta:,})" if delta != "" else ""
        print(f"| {fam} | {a:,} | {b:,} | {led.get('A_minus_B', (a or 0) - (b or 0)):,}{extra} |")


def _print_suite_table(suite_dir: Path) -> None:
    suite_dir = suite_dir.expanduser().resolve()
    report_md = suite_dir / "comparison_report.md"
    manifest_path = suite_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    if report_md.is_file():
        print(report_md.read_text(encoding="utf-8"))
        if manifest:
            _print_ab_ledger(manifest)
        return
    eval_clean = json.loads((suite_dir / "eval_clean.json").read_text(encoding="utf-8"))
    print("\n=== Benchmark suite ===\n")
    print(f"Suite: {suite_dir.name}")
    print(
        f"Match target: {manifest.get('param_match_target', '?')} ({manifest.get('match_target_count', '?')})"
    )
    print(f"Reference ledger A: {manifest.get('target_trainable_A', '?')}")
    print(f"Reference ledger B: {manifest.get('target_gradient_active_B', '?')}")
    _print_ab_ledger(manifest)
    for fam, data in eval_clean.get("families", {}).items():
        va = data.get("best_val_acc")
        ta = data.get("test_acc")
        print(
            f"  {fam}: val={va:.4f} @ ep {data.get('best_epoch')} "
            f"test={ta if ta is not None else 'N/A'}"
        )


def main() -> int:
    _ensure_src_on_path()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite-dir", type=Path, default=None, help="Benchmark suite with manifest.json"
    )
    p.add_argument("--v2-run-dir", type=Path, default=None)
    p.add_argument("--artificial-run-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--markdown-out", type=Path, default=None)
    args = p.parse_args()

    if args.suite_dir is not None:
        _print_suite_table(args.suite_dir)
        return 0

    if args.v2_run_dir is None or args.artificial_run_dir is None:
        print("Provide --suite-dir OR both --v2-run-dir and --artificial-run-dir", file=sys.stderr)
        return 1

    from nn_model.benchmark.param_ledger import ledger_cortical
    from nn_model_artificial.eval import evaluate_test_split
    from nn_model_artificial.eval import load_model_from_run as load_art
    from nn_model_biological.common.eval import (
        evaluate_test_split as eval_v2,
    )
    from nn_model_biological.common.eval import (
        load_model_from_run as load_v2,
    )
    from nn_model_biological.common.eval import load_run_config as load_v2_config
    from nn_model_biological.common.task_model import PMNISTBioModel

    v2_dir = args.v2_run_dir.expanduser().resolve()
    art_dir = args.artificial_run_dir.expanduser().resolve()
    v2m = _load_metrics(v2_dir)
    artm = _load_metrics(art_dir)

    v2_model, v2_cfg, dev, cache, _v2_perm, v2_meta = load_v2(v2_dir, device=args.device)
    art_model, art_cfg, dev2, cache2, art_meta = load_art(art_dir, device=args.device)
    v2_test = eval_v2(v2_model, cache, device=dev, batch_size=128)
    art_test = evaluate_test_split(art_model, cache2, device=dev2, batch_size=128)

    cfg_v2, _ = load_v2_config(v2_dir)
    v2_probe = PMNISTBioModel.from_artifacts(cfg_v2.cell.artifacts_dir, cfg_v2, device="cpu")
    led = ledger_cortical(v2_probe)

    art_cfg_json = artm["cfg"]
    rows = [
        ("Model", "Cortical", "Artificial GRU"),
        (
            "Ledger A (trainable)",
            f"{led.trainable:,}",
            f"{int(art_cfg_json.get('baseline_trainable', 0)):,}",
        ),
        ("Ledger B (gradient-active)", f"{led.gradient_active:,}", "≈ A"),
        ("Ledger C (total storage)", f"{led.total_storage:,}", "—"),
        ("Best val acc", f"{v2m['best_val_acc']:.4f}", f"{artm['best_val_acc']:.4f}"),
        ("Test acc", f"{v2_test['test_acc']:.4f}", f"{art_test['test_acc']:.4f}"),
    ]

    print("\n=== Cortical vs Artificial GRU ===\n")
    for a, b, c in rows:
        print(f"| {a} | {b} | {c} |")

    if args.markdown_out:
        lines = ["| " + " | ".join(r[0] for r in rows) + " |", "|---|---|"]
        for r in rows[1:]:
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} |")
        args.markdown_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

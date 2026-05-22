#!/usr/bin/env python3
"""Compare V2 biological run vs artificial GRU run (thesis table)."""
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
        "df": df,
    }


def main() -> int:
    _ensure_src_on_path()
    from nn_model_artificial.eval import evaluate_test_split, load_model_from_run as load_art
    from nn_model.v2.eval import evaluate_test_split as eval_v2, load_model_from_run as load_v2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-run-dir", type=Path, required=True)
    p.add_argument("--artificial-run-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--markdown-out", type=Path, default=None)
    args = p.parse_args()

    v2_dir = args.v2_run_dir.expanduser().resolve()
    art_dir = args.artificial_run_dir.expanduser().resolve()
    v2m = _load_metrics(v2_dir)
    artm = _load_metrics(art_dir)

    v2_model, v2_cfg, dev, cache, _ = load_v2(v2_dir, device=args.device)
    art_model, art_cfg, dev2, cache2, _ = load_art(art_dir, device=args.device)
    v2_test = eval_v2(v2_model, cache, device=dev, batch_size=128)
    art_test = evaluate_test_split(art_model, cache2, device=dev2, batch_size=128)

    v2_trainable = "N/A"
    try:
        from nn_model.v2.viz import count_trainable_parameters

        v2_trainable = f"{count_trainable_parameters(v2_model):,}"
    except Exception:
        pass

    art_cfg_json = artm["cfg"]
    rows = [
        ("Model", "V2 biological", "Artificial GRU"),
        (
            "Hidden size",
            "H=512 (prod topology)",
            f"H_gru={art_cfg.hidden_size}",
        ),
        (
            "Trainable params",
            v2_trainable,
            f"{int(art_cfg_json.get('baseline_trainable', 0)):,}",
        ),
        ("Best val acc", f"{v2m['best_val_acc']:.4f}", f"{artm['best_val_acc']:.4f}"),
        ("Test acc", f"{v2_test['test_acc']:.4f}", f"{art_test['test_acc']:.4f}"),
        ("LR / epochs", f"{v2_cfg.lr} / {v2_cfg.epochs}", f"{art_cfg.lr} / {art_cfg.epochs}"),
        ("Seed (loader)", str(v2m["cfg"].get("seed", "?")), str(artm["cfg"].get("loader_contract", {}).get("global_seed_before_loaders", "?"))),
    ]

    print("\n=== V2 vs Artificial GRU ===\n")
    for a, b, c in rows:
        print(f"| {a} | {b} | {c} |")

    if args.markdown_out:
        lines = ["| " + " | ".join(r[0] for r in rows) + " |", "|---|---|"]
        for r in rows[1:]:
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} |")
        args.markdown_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

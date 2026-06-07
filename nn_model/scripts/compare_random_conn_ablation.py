#!/usr/bin/env python3
"""Print val accuracy for random-connectivity ablation vs brain baseline and art controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import resolve_run_dir


def _best_val(run_id: str) -> tuple[float | None, int | None]:
    d = resolve_run_dir(run_id, root=ROOT)
    if d is None:
        return None, None
    meta = d / "best_meta.json"
    if not meta.is_file():
        return None, None
    raw = json.loads(meta.read_text(encoding="utf-8"))
    acc = raw.get("val_acc")
    if acc is None:
        acc = raw.get("best_val_acc")
    ep = raw.get("epoch")
    if ep is None:
        ep = raw.get("best_epoch")
    if acc is None:
        return None, None
    return float(acc), int(ep) if ep is not None else None


def main() -> int:
    pairs = [
        (
            "GRU",
            "gru_bio_H512_p28_random_conn_builtin_baseline",
            "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
            "art_gru_H512_p28_B11951",
        ),
        (
            "RNN full",
            "rnn_bio_full_H512_p28_random_conn_builtin_baseline",
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
            "art_rnn_H512_p28_B10927",
        ),
    ]
    print("Random connectivity ablation (p28, heterogeneous builtin tau)\n")
    for label, random_id, brain_id, art_id in pairs:
        r_acc, r_ep = _best_val(random_id)
        b_acc, b_ep = _best_val(brain_id)
        a_acc, a_ep = _best_val(art_id)
        print(f"=== {label} ===")
        for name, acc, ep in [
            ("random conn", r_acc, r_ep),
            ("brain wiring", b_acc, b_ep),
            ("art B-match", a_acc, a_ep),
        ]:
            if acc is None:
                print(f"  {name:14s}: (missing)")
            else:
                print(f"  {name:14s}: {acc:.4f} @ epoch {ep}")
        if r_acc is not None and b_acc is not None:
            print(f"  random - brain: {r_acc - b_acc:+.4f}")
        if r_acc is not None and a_acc is not None:
            print(f"  random - art:   {r_acc - a_acc:+.4f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

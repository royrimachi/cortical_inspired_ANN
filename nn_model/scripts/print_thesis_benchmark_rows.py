#!/usr/bin/env python3
"""Print LaTeX table rows from a completed benchmark suite directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _pct(x: float | None) -> str:
    if x is None:
        return r"\textit{TBD}"
    return rf"\SI{{{100.0 * x:.2f}}}{{\percent}}"


def _row(
    label: str,
    epochs: int,
    best_ep: int,
    val: float | None,
    test: float | None,
    h: int | str,
    stop: str | None = None,
) -> str:
    ep_col = str(epochs) if stop is None or stop == "completed" else f"{epochs}*"
    return f"{label} & {ep_col} & {best_ep} & {_pct(val)} & {_pct(test)} & {h} \\\\"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite-dir", type=Path, required=True)
    ap.add_argument("--cortical-epochs", type=int, default=None)
    ap.add_argument("--cortical-h", type=int, default=512)
    args = ap.parse_args()

    suite = Path(args.suite_dir).expanduser().resolve()
    if not (suite / "manifest.json").is_file():
        print(f"ERROR: no manifest.json in {suite}", file=sys.stderr)
        return 1

    manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    eval_clean = json.loads((suite / "eval_clean.json").read_text(encoding="utf-8"))
    families = eval_clean.get("families", {})
    baselines = manifest.get("param_ledger_baselines", {})
    art_epochs = int(manifest.get("artificial_epochs_trained", manifest.get("epochs", 0)))
    cort_epochs = args.cortical_epochs or int(manifest.get("cortical_epochs_trained", 50))

    match = manifest.get("match_label") or (
        "B" if manifest.get("param_match_target") == "gradient_active_B" else "A"
    )
    p = manifest.get("pixels_per_step", "?")

    print(f"% suite: {suite.name}  p={p}  match={match}")
    print(r"\midrule")

    cort = families.get("cortical", {})
    print(
        _row(
            "Cortical (ref.)",
            cort_epochs,
            int(cort.get("best_epoch", 0)),
            cort.get("best_val_acc"),
            cort.get("test_acc"),
            args.cortical_h,
        )
    )

    for fam, tag in (("gru", "GRU"), ("rnn", "RNN")):
        data = families.get(fam, {})
        h = baselines.get(fam, {}).get("hidden_size", "?")
        suffix = f" ({match}-match)" if match else ""
        fam_epochs = int(data.get("epochs_completed", art_epochs))
        fam_stop = data.get("stop_reason")
        print(
            _row(
                f"{tag}{suffix}",
                fam_epochs,
                int(data.get("best_epoch", 0)),
                data.get("best_val_acc"),
                data.get("test_acc"),
                h,
                stop=fam_stop,
            )
        )

    ckpt = manifest.get("checkpoint_roots", {})
    if ckpt:
        print("% checkpoint_roots:", json.dumps(ckpt))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_NN_MODEL_ROOT / "src"))
    raise SystemExit(main())

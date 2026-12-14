#!/usr/bin/env python3
"""Evaluate a saved artificial GRU run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    sys.path.insert(0, str((_NN_MODEL_ROOT / "src").resolve()))


def main() -> int:
    _ensure_src_on_path()
    from nn_model_artificial.eval import (
        collect_predictions,
        evaluate_test_split,
        load_model_from_run,
        plot_confusion_matrix,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--unsafe-load", action="store_true")
    p.add_argument("--confusion-out", type=Path, default=None)
    args = p.parse_args()

    model, cfg, dev, cache, meta = load_model_from_run(
        args.run_dir,
        device=args.device,
        weights_only=not args.unsafe_load,
    )
    metrics = evaluate_test_split(model, cache, device=dev, batch_size=args.batch_size)
    print(f"test_loss={metrics['test_loss']:.6f} test_acc={metrics['test_acc']:.4f}")
    print(f"best_val_acc={meta.get('best_val_acc')} H_gru={cfg.hidden_size}")

    if args.confusion_out is not None:
        import matplotlib.pyplot as plt

        y_true, y_pred = collect_predictions(
            model.forward, cache, device=dev, batch_size=args.batch_size
        )
        fig = plot_confusion_matrix(y_true, y_pred, title="Artificial GRU test CM")
        args.confusion_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.confusion_out, dpi=150)
        plt.close(fig)
        print(f"saved {args.confusion_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

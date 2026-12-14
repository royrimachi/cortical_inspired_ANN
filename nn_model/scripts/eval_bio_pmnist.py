#!/usr/bin/env python3
"""Evaluate a saved V2 p-MNIST run: test metrics and optional prediction plots."""

from __future__ import annotations

import argparse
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
    from nn_model_biological.common.eval import (
        DEFAULT_EVAL_BATCH_SIZE,
        collect_predictions,
        evaluate_test_split,
        load_model_from_run,
        misclassified_indices,
        plot_confusion_matrix,
        plot_predictions,
        predict_batch,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir", type=Path, required=True, help="Run folder with config.json and best_model.pt"
    )
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument(
        "--unsafe-load",
        action="store_true",
        help="torch.load(weights_only=False) for legacy checkpoints",
    )
    p.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Comma-separated test indices to plot, e.g. 0,42,99",
    )
    p.add_argument("--plot-out", type=Path, default=None, help="Save prediction grid to PNG")
    p.add_argument("--confusion-out", type=Path, default=None, help="Save confusion matrix PNG")
    p.add_argument(
        "--misclass", type=int, default=0, help="Plot N misclassified test examples (0=skip)"
    )
    args = p.parse_args()

    model, cfg, dev, cache, perm, meta = load_model_from_run(
        args.run_dir,
        checkpoint=args.checkpoint,
        device=args.device,
        weights_only=not args.unsafe_load,
    )
    metrics = evaluate_test_split(
        model,
        cache,
        device=dev,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )
    best_val = meta.get("best_val_acc", "")
    print(f"run_dir={Path(args.run_dir).resolve()}")
    print(f"pixels_per_step={cfg.pixels_per_step} seq_len={cache.seq_len} device={dev}")
    print(
        f"test_loss={metrics['test_loss']:.6f} test_acc={metrics['test_acc']:.4f} "
        f"n_test={metrics['n_test']} (training best_val_acc={best_val})"
    )

    if args.confusion_out is not None:
        y_true, y_pred = collect_predictions(
            model.forward,
            cache,
            device=dev,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            split="test",
        )
        fig = plot_confusion_matrix(y_true, y_pred, title="V2 test confusion matrix")
        args.confusion_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.confusion_out, dpi=150)
        print(f"saved confusion matrix -> {args.confusion_out}")

    indices: list[int] | None = None
    if args.indices:
        indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
    elif args.misclass > 0:
        indices = misclassified_indices(
            model.forward,
            cache,
            device=dev,
            batch_size=args.batch_size,
            max_n=int(args.misclass),
            max_batches=args.max_batches,
        )
        print(f"misclassified indices (first {len(indices)}): {indices}")

    if indices and args.plot_out is not None:
        u = cache.test_u[indices]
        y = cache.test_y[indices]
        logits, _ = predict_batch(model, u, dev)
        fig = plot_predictions(u, y, perm, logits, indices=list(range(len(indices))))
        args.plot_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot_out, dpi=150)
        print(f"saved predictions -> {args.plot_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Gate G0: sklearn logistic on flattened permuted MNIST (non-temporal baseline)."""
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
    from nn_model.challenges.permuted_mnist.sanity import run_gate_g0

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--mnist-root", type=Path, default=None)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--max-train-batches", type=int, default=50)
    args = p.parse_args()

    out = run_gate_g0(
        perm_seed=int(args.perm_seed),
        mnist_root=args.mnist_root.expanduser().resolve() if args.mnist_root else None,
        val_size=int(args.val_size),
        max_train_batches=int(args.max_train_batches),
    )
    print(out["note"])
    print(f"Gate G0 val_acc={out['val_acc']:.4f} passed={out['passed']}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""G0: stimulus-only discrimination (spike count vs midpoint)."""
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
    from nn_model.challenges.whisker_frequency.sanity import stimulus_only_accuracy
    from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hz-low", type=float, default=20.0)
    p.add_argument("--hz-high", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--n-trials", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch

    gen = StimulusGenerator(
        StimulusConfig(hz_class0=args.hz_low, hz_class1=args.hz_high, dt_ms=1.0, steps=args.steps)
    )
    acc = stimulus_only_accuracy(
        gen,
        n_trials=int(args.n_trials),
        seed=int(args.seed),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    print(f"stimulus_only_accuracy={acc:.4f} (target > 0.85 for 20 vs 40 Hz)")
    return 0 if acc > 0.85 else 1


if __name__ == "__main__":
    raise SystemExit(main())

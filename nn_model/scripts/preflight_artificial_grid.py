#!/usr/bin/env python3
"""Preflight for artificial-only grid training (no refs.json, no bio runs)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NN_MODEL_ROOT / "src"))


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _resolve_artifacts(raw: str | None) -> Path:
    if raw:
        p = Path(raw).expanduser()
        p = (_NN_MODEL_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    else:
        p = (_NN_MODEL_ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-dir", type=str, default=None)
    ap.add_argument("--pixels-per-step", type=str, default="16,28")
    ap.add_argument("--match", type=str, default="A,B")
    ap.add_argument("--model-type", type=str, default="gru,rnn")
    ap.add_argument("--run-date", type=str, default="DRYRUN")
    args = ap.parse_args()

    from nn_model.benchmark.artificial_layout import checkpoint_root
    from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts, match_target_count
    from nn_model_artificial.param_match import solve_hidden_size

    artifacts_dir = _resolve_artifacts(args.artifacts_dir)
    errors: list[str] = []

    if not artifacts_dir.is_dir():
        errors.append(f"artifacts_dir missing: {artifacts_dir}")

    pixels_steps = [int(x) for x in _parse_csv(args.pixels_per_step)]
    matches = [x.upper() for x in _parse_csv(args.match)]
    model_types = _parse_csv(args.model_type)
    target_map = {"A": "trainable_A", "B": "gradient_active_B"}

    for p in pixels_steps:
        cache = artifacts_dir / f"pmnist_cache_p{p}.pt"
        if not cache.is_file():
            errors.append(f"missing cache: {cache}")
        if not errors:
            led = cortical_ledger_from_artifacts(artifacts_dir, pixels_per_step=p)
            print(f"\np={p}  ledger A={led.trainable:,}  B={led.gradient_active:,}")
            for match in matches:
                key = target_map.get(match)
                if key is None:
                    errors.append(f"invalid match {match!r}")
                    continue
                target = match_target_count(led, key)
                for mt in model_types:
                    h, actual, delta = solve_hidden_size(target, model_type=mt, input_dim=p)  # type: ignore[arg-type]
                    ckpt = checkpoint_root(mt, match, p, args.run_date)  # type: ignore[arg-type]
                    print(
                        f"  {match} {mt}: target={target:,} H={h} params={actual:,} "
                        f"delta={delta:+d} -> {ckpt.relative_to(_NN_MODEL_ROOT)}"
                    )

    manifest = _NN_MODEL_ROOT / "runs" / "artificial" / f"grid_manifest_{args.run_date}.json"
    print(f"\nAfter training, manifest -> {manifest.relative_to(_NN_MODEL_ROOT)}")

    if errors:
        print("\nERRORS:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    print("\nPreflight OK (artifacts-only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

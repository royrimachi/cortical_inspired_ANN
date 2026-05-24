#!/usr/bin/env python3
"""Preflight checks for bio vs artificial benchmark suites (no GPU training)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NN_MODEL_ROOT / "src"))

from nn_model.benchmark.artificial_layout import checkpoint_root, match_label, suite_dir
from nn_model.benchmark.param_ledger import ledger_cortical, match_target_count
from nn_model.benchmark.protocol import load_protocol
from nn_model.benchmark.refs import load_refs, resolve_cortical_ref
from nn_model_artificial.param_match import solve_hidden_size
from nn_model_biological.common.eval import load_run_config
from nn_model_biological.common.task_model import PMNISTBioModel

PROTOCOLS = (
    ("p16_50ep", "benchmark/configs/p16_50ep.yaml"),
    ("p16_50ep_B", "benchmark/configs/p16_50ep_B.yaml"),
    ("p28_matchA", "benchmark/configs/p28_matchA.yaml"),
    ("p28_matchB", "benchmark/configs/p28_matchB.yaml"),
)


def _resolve_cache(ref_cfg: dict, p_step: int) -> Path:
    cache_path = Path(str(ref_cfg.get("cache_path", ""))).expanduser()
    if cache_path.is_file():
        return cache_path.resolve()
    cell = ref_cfg.get("cell") or {}
    fallback = Path(str(cell.get("artifacts_dir", ""))) / f"pmnist_cache_p{p_step}.pt"
    return fallback.resolve()


def _check_ref(key: str, refs: dict[str, str], *, required: bool) -> list[str]:
    errors: list[str] = []
    if key not in refs:
        msg = f"ref key missing: {key!r}"
        return [msg] if required else [f"WARN: {msg}"]
    p = Path(refs[key])
    if not p.is_absolute():
        p = (_NN_MODEL_ROOT / p).resolve()
    for name in ("config.json", "best_model.pt"):
        if not (p / name).is_file():
            errors.append(f"{key}: missing {name} at {p}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite-date", default="DRYRUN", help="YYYYMMDD tag for layout preview")
    ap.add_argument("--refs", type=Path, default=None)
    args = ap.parse_args()

    refs = load_refs(args.refs)
    errors: list[str] = []
    warnings: list[str] = []

    required_keys = {load_protocol(_NN_MODEL_ROOT / rel).cortical_ref_key for _, rel in PROTOCOLS}
    for key in sorted(required_keys):
        for msg in _check_ref(key, refs, required=True):
            errors.append(msg)

    if _check_ref("p16_cortical", refs, required=False):
        warnings.extend(_check_ref("p16_cortical", refs, required=False))

    print("=== Cortical refs ===")
    for key in sorted(required_keys):
        p = resolve_cortical_ref(key, refs)
        print(f"  {key}: {p}")

    print("\n=== Ledger + hidden-size preview ===")
    rows: list[dict] = []
    for name, rel in PROTOCOLS:
        protocol = load_protocol(_NN_MODEL_ROOT / rel)
        cortical_dir = resolve_cortical_ref(protocol.cortical_ref_key, refs)
        ref_cfg = json.loads((cortical_dir / "config.json").read_text(encoding="utf-8"))
        p_step = int(ref_cfg.get("pixels_per_step", protocol.pixels_per_step))
        cache = _resolve_cache(ref_cfg, p_step)
        if not cache.is_file():
            errors.append(f"{name}: cache not found: {cache}")

        v2_cfg, _ = load_run_config(cortical_dir)
        model = PMNISTBioModel.from_artifacts(v2_cfg.cell.artifacts_dir, v2_cfg, device="cpu")
        led = ledger_cortical(model)
        target = match_target_count(led, protocol.param_match_target)
        match = match_label(protocol.param_match_target)
        sdir = suite_dir(p_step, match, args.suite_date)
        print(f"\n--- {name} (p={p_step}, match={match}, target={target:,}) ---")
        print(f"  suite_dir:     {sdir.relative_to(_NN_MODEL_ROOT)}")
        print(f"  ledger A/B:    {led.trainable:,} / {led.gradient_active:,}")
        print(f"  cache:         {cache}")

        for fam in protocol.train_families:
            h, actual, delta = solve_hidden_size(
                target,
                model_type=fam,  # type: ignore[arg-type]
                input_dim=int(ref_cfg.get("input_dim", p_step)),
            )
            ckpt = checkpoint_root(fam, match, p_step, args.suite_date)
            print(
                f"  {fam}: H={h} params={actual:,} delta={delta:+d}  "
                f"-> {ckpt.relative_to(_NN_MODEL_ROOT)}"
            )
            rows.append(
                {
                    "protocol": name,
                    "p": p_step,
                    "match": match,
                    "family": fam,
                    "target": target,
                    "hidden_size": h,
                    "params": actual,
                    "suite_dir": str(sdir),
                    "checkpoint_root": str(ckpt),
                }
            )

    index_path = _NN_MODEL_ROOT / "runs" / "artificial" / "preflight_preview.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps({"suite_date": args.suite_date, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote preview -> {index_path.relative_to(_NN_MODEL_ROOT)}")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  {w}")

    if errors:
        print("\nERRORS:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    print("\nPreflight OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

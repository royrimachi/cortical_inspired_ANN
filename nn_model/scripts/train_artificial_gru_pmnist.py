#!/usr/bin/env python3
"""Train parameter-matched engineering GRU baseline (nn_model_artificial only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def count_v2_reference_trainable(reference_run_dir: Path) -> int:
    """One-way bridge: count biological V2 params without importing v2 into artificial."""
    from nn_model.v2.config import V2CellConfig, V2ModelConfig
    from nn_model.v2.eval import load_run_config as load_v2_config
    from nn_model.v2.task_model import PMNISTV2Model
    from nn_model.v2.viz import count_trainable_parameters

    cfg, _meta = load_v2_config(reference_run_dir)
    model = PMNISTV2Model.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    return count_trainable_parameters(model)


def main() -> int:
    _ensure_src_on_path()
    from nn_model_artificial.config import RunSpec
    from nn_model_artificial.device import resolve_device
    from nn_model_artificial.experiment import run_experiment
    from nn_model_artificial.param_match import solve_hidden_size

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference-run-dir",
        type=Path,
        required=True,
        help="V2 run dir (config.json used for hparams + trainable count)",
    )
    p.add_argument(
        "--runs-root",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "artificial_gru",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--pixels-per-step", type=int, default=None)
    p.add_argument("--target-params", type=int, default=None, help="Override V2 count")
    p.add_argument("--hidden-size", type=int, default=None, help="Skip search; fix H_gru")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    args = p.parse_args()

    ref_dir = Path(args.reference_run_dir).expanduser().resolve()
    ref_cfg = json.loads((ref_dir / "config.json").read_text(encoding="utf-8"))

    target = (
        int(args.target_params)
        if args.target_params is not None
        else count_v2_reference_trainable(ref_dir)
    )
    p_step = int(args.pixels_per_step or ref_cfg.get("pixels_per_step", 16))
    cache_path = Path(ref_cfg.get("cache_path", "")).resolve()
    if not cache_path.is_file():
        art = Path(ref_cfg["cell"]["artifacts_dir"])
        cache_path = art / f"pmnist_cache_p{p_step}.pt"

    input_dim = int(ref_cfg.get("input_dim", 16))
    num_classes = int(ref_cfg.get("num_classes", 10))

    if args.hidden_size is not None:
        h_gru = int(args.hidden_size)
        from nn_model_artificial.param_match import count_baseline_params

        actual = count_baseline_params(h_gru, input_dim=input_dim, num_classes=num_classes)
        delta = actual - target
    else:
        h_gru, actual, delta = solve_hidden_size(
            target, input_dim=input_dim, num_classes=num_classes
        )

    print(f"reference_trainable={target:,}")
    print(f"baseline H_gru={h_gru} trainable={actual:,} delta={delta:+,}")

    spec = RunSpec(
        run_id="artificial_match",
        pixels_per_step=p_step,
        lr=float(args.lr if args.lr is not None else ref_cfg.get("lr", 1e-3)),
        epochs=int(args.epochs if args.epochs is not None else ref_cfg.get("epochs", 50)),
        batch_size=int(
            args.batch_size if args.batch_size is not None else ref_cfg.get("batch_size", 64)
        ),
        weight_decay=float(
            args.weight_decay
            if args.weight_decay is not None
            else ref_cfg.get("weight_decay", 0.01)
        ),
        grad_clip_max=float(ref_cfg.get("grad_clip_max", 0.0)),
        seed=int(args.seed if args.seed is not None else ref_cfg.get("seed", 0)),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        output_dir=args.output_dir,
        reference_run_dir=ref_dir,
        target_trainable=target,
    )

    result = run_experiment(
        spec,
        cache_path=cache_path,
        hidden_size=h_gru,
        reference_trainable=target,
        runs_root=args.runs_root.expanduser().resolve(),
        device=resolve_device(args.device),
    )
    print(
        f"Done H_gru={result.hidden_size} best_val_acc={result.best_val_acc:.4f} "
        f"@ epoch {result.best_epoch} -> {result.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

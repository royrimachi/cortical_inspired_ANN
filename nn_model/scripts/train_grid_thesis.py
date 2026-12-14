#!/usr/bin/env python3
"""Fail-safe thesis grid for PMNIST V2 (7 strategic runs, early stopping).

Supports ``--pixels-per-step 16`` or ``28``. Run ids use prefix ``P16_`` / ``P28_``.
Builtin runs use literature τ (20/10/15/15 ms); ``*_TauExt`` uses ``membrane_tau_ms.json``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import traceback
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_TAU_JSON = (
    _NN_MODEL_ROOT.parent
    / "brain_data_extraction"
    / "data"
    / "generated"
    / "prod-run"
    / "membrane_tau_ms.json"
)


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _lam_tag(lam: float) -> str:
    if lam == 1.0:
        return "lam1"
    return f"lam{lam:g}".replace(".", "p")


def _lr_tag(lr: float) -> str:
    if lr == 1e-3:
        return "lr1e-3"
    if lr == 3e-3:
        return "lr3e-3"
    if lr == 5e-4:
        return "lr5e-4"
    return f"lr{lr:g}"


def _make_run_name(spec_id: str, p: int, lr: float, lam: float, pool: str) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    pool_s = "poollast" if pool == "last" else "poolmean_tail"
    return f"EXP_{ts}_{spec_id}_p{p}_{_lr_tag(lr)}_{_lam_tag(lam)}_{pool_s}"


def _grid_prefix(pixels_per_step: int) -> str:
    if pixels_per_step not in (16, 28):
        raise ValueError(f"unsupported pixels_per_step={pixels_per_step} (expected 16 or 28)")
    return f"P{pixels_per_step}_"


def _print_tau_preflight(tau_json: Path | None, tau_json_ok: bool) -> None:
    from nn_model.tau_config import (
        DEFAULT_TAU_PC_MS,
        DEFAULT_TAU_PV_MS,
        DEFAULT_TAU_SST_MS,
        DEFAULT_TAU_VIP_MS,
        _read_tau_json,
        resolve_tau_ms,
    )

    print(
        "  builtin τ (ms): "
        f"PC={DEFAULT_TAU_PC_MS} PV={DEFAULT_TAU_PV_MS} "
        f"SST={DEFAULT_TAU_SST_MS} VIP={DEFAULT_TAU_VIP_MS}"
    )
    if tau_json_ok and tau_json is not None:
        extracted = _read_tau_json(tau_json.resolve())
        print(f"  extracted τ from {tau_json}:")
        for k, v in extracted.items():
            print(f"    {k} = {v:.6g} ms")
        lit = resolve_tau_ms(
            tau_config=None, tau_pc_ms=None, tau_pv_ms=None, tau_sst_ms=None, tau_vip_ms=None
        )
        print(f"  (resolve with tau_config=None → same as builtin: PC={lit[0]} …)")
    else:
        print("  extracted τ: SKIPPED (tau JSON missing or invalid)")


def _build_grid_specs(
    *,
    pixels_per_step: int,
    epochs: int,
    batch_size: int,
    tau_json: Path | None,
    tau_json_ok: bool,
    thalamic_targets: tuple[str, ...] | None = None,
    readout_bins: tuple[str, ...] | None = None,
) -> list:
    from nn_model_biological.common.experiment import RunSpec

    prefix = _grid_prefix(pixels_per_step)
    tau_ext = tau_json.resolve() if tau_json_ok and tau_json is not None else None

    def _base(
        run_id: str,
        lr: float,
        lam: float,
        pool: str = "last",
        tau_source: str = "builtin",
        tau_cfg: Path | None = None,
        *,
        cell_type: str = "gru_bio",
        grad_clip_max: float = 0.0,
    ) -> RunSpec:
        return RunSpec(
            run_id=run_id,
            pixels_per_step=pixels_per_step,
            lr=lr,
            lambda_r=lam,
            lambda_z=lam,
            lambda_h=lam,
            readout_pool=pool,  # type: ignore[arg-type]
            readout_tail_steps=5,
            epochs=epochs,
            batch_size=batch_size,
            tau_config=tau_cfg,
            tau_source=tau_source,  # type: ignore[arg-type]
            cell_type=cell_type,  # type: ignore[arg-type]
            grad_clip_max=grad_clip_max,
            thalamic_targets=thalamic_targets,
            readout_bins=readout_bins,
        )

    specs = [
        _base(f"{prefix}Base", 1e-3, 1.0),
        _base(f"{prefix}C", 3e-3, 1.0),
        _base(f"{prefix}Elman", 5e-3, 1.0, cell_type="rnn_bio", grad_clip_max=10.0),
        _base(f"{prefix}ElmanFull", 5e-3, 1.0, cell_type="rnn_bio_full", grad_clip_max=10.0),
        _base(f"{prefix}Mem", 1e-3, 0.5),
        _base(f"{prefix}Stiff", 5e-4, 2.0),
        _base(f"{prefix}Tail", 1e-3, 1.0, pool="mean_tail"),
        _base(f"{prefix}LRmid", 5e-4, 1.0),
    ]
    if tau_ext is not None:
        specs.append(
            _base(
                f"{prefix}TauExt",
                1e-3,
                1.0,
                tau_source="extracted",
                tau_cfg=tau_ext,
            )
        )
    return specs


def _preflight_cuda(device: str) -> None:
    from nn_model_biological.common.device import resolve_device

    dev = resolve_device(device)
    if dev.type != "cuda":
        return
    x = torch.zeros(1, device=dev)
    _ = x + 1
    del x
    _cleanup_gpu()


def _configure_stdio_line_buffering() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
            sys.stderr.reconfigure(line_buffering=True)
        except (ValueError, OSError):
            pass


def main() -> int:
    _configure_stdio_line_buffering()
    _ensure_src_on_path()
    from nn_model_biological.common.experiment import run_experiment

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, required=True)
    p.add_argument(
        "--runs-root",
        type=Path,
        default=_NN_MODEL_ROOT / "runs" / "v2_grid_thesis_night",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--pixels-per-step", type=int, default=28)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument(
        "--tau-json",
        type=Path,
        default=_DEFAULT_TAU_JSON,
        help="membrane_tau_ms.json for *_TauExt (extracted HOC-proxy τ)",
    )
    p.add_argument(
        "--require-tau-json",
        action="store_true",
        help="Exit with error if tau JSON is missing (recommended for full grid)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size (larger may improve GPU utilization)",
    )
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated run ids, e.g. P16_Base,P16_C",
    )
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument(
        "--thalamic-targets",
        type=str,
        nargs="+",
        default=None,
        help="Bin labels receiving thalamic drive (default: L4_PC L6_PC)",
    )
    p.add_argument(
        "--readout-bins",
        type=str,
        nargs="+",
        default=None,
        help="Bin labels for readout (default: L23_PC L5_PC)",
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate cache/tau and print planned runs; do not train",
    )
    args = p.parse_args()

    artifacts_dir = args.artifacts_dir.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    errors_log = runs_root / "grid_errors.log"

    cache_path = artifacts_dir / f"pmnist_cache_p{args.pixels_per_step}.pt"
    if not cache_path.is_file():
        print(f"ERROR: missing cache {cache_path}", file=sys.stderr)
        print(
            "Build with: cd cortical_v2_prep && "
            f"python -m cortical_v2_prep.build_mnist_cache --pixels-per-step {args.pixels_per_step}",
            file=sys.stderr,
        )
        return 1

    tau_json = args.tau_json.expanduser().resolve()
    tau_json_ok = False
    tau_read_err: str | None = None
    if tau_json.is_file():
        try:
            _ensure_src_on_path()
            from nn_model.tau_config import _read_tau_json

            _read_tau_json(tau_json)
            tau_json_ok = True
        except Exception as exc:
            tau_read_err = str(exc)
    if not tau_json_ok:
        msg = f"tau JSON not usable ({tau_json})"
        if tau_read_err:
            msg += f": {tau_read_err}"
        if args.require_tau_json:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 1
        print(f"WARNING: {msg}; *_TauExt will be skipped", file=sys.stderr)

    thal_tgt = tuple(args.thalamic_targets) if args.thalamic_targets else None
    ro_bins = tuple(args.readout_bins) if args.readout_bins else None

    prefix = _grid_prefix(int(args.pixels_per_step))
    print("\n" + "=" * 72)
    print(
        f"  THESIS GRID PREFLIGHT  p={args.pixels_per_step}  epochs={args.epochs}  "
        f"batch={args.batch_size}"
    )
    if thal_tgt:
        print(f"  thalamic_targets: {list(thal_tgt)}")
    if ro_bins:
        print(f"  readout_bins: {list(ro_bins)}")
    print("=" * 72)
    _print_tau_preflight(tau_json if tau_json_ok else None, tau_json_ok)
    print(f"  runs_root: {runs_root}")
    print(f"  cache: {cache_path}")
    print(
        f"  planned runs: {prefix}Base, {prefix}C, {prefix}Elman, {prefix}ElmanFull, "
        f"{prefix}Mem, {prefix}Stiff, {prefix}Tail, {prefix}LRmid",
        end="",
    )
    if tau_json_ok:
        print(f", {prefix}TauExt")
    else:
        print(" (no TauExt)")
    print("=" * 72 + "\n")

    if args.preflight_only:
        print("Preflight-only: exiting without training.")
        return 0

    try:
        _preflight_cuda(args.device or "cuda")
    except Exception as exc:
        print(f"ERROR: CUDA preflight failed: {exc}", file=sys.stderr)
        return 1

    only_set: set[str] | None = None
    if args.only:
        only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    grid_specs = _build_grid_specs(
        pixels_per_step=int(args.pixels_per_step),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        tau_json=tau_json,
        tau_json_ok=tau_json_ok,
        thalamic_targets=thal_tgt,
        readout_bins=ro_bins,
    )

    summary_fields = [
        "run_id",
        "status",
        "p",
        "T",
        "lr",
        "lambda_r",
        "lambda_z",
        "lambda_h",
        "pool",
        "tau_source",
        "best_val_acc",
        "best_epoch",
        "final_train_acc",
        "final_val_acc",
        "stop_reason",
        "epochs_completed",
        "early_stopped",
        "wall_s",
        "output_dir",
        "error",
    ]
    summary_rows: list[dict[str, Any]] = []

    for base in grid_specs:
        if only_set is not None and base.run_id not in only_set:
            continue

        lam = base.lambda_r
        run_name = _make_run_name(
            base.run_id,
            int(args.pixels_per_step),
            base.lr,
            lam,
            base.readout_pool,
        )
        spec = replace(
            base,
            run_name=run_name,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
        )

        print("\n" + "#" * 72)
        print(f"  THESIS GRID RUN {spec.run_id}")
        print("#" * 72)

        t0 = datetime.now(UTC)
        row: dict[str, Any] = {
            "run_id": spec.run_id,
            "status": "failed",
            "p": spec.pixels_per_step,
            "T": "",
            "lr": spec.lr,
            "lambda_r": spec.lambda_r,
            "lambda_z": spec.lambda_z,
            "lambda_h": spec.lambda_h,
            "pool": spec.readout_pool,
            "tau_source": spec.tau_source,
            "best_val_acc": "",
            "best_epoch": "",
            "final_train_acc": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "early_stopped": "",
            "wall_s": "",
            "output_dir": "",
            "error": "",
        }

        try:
            import time as _time

            wall_t0 = _time.perf_counter()
            result = run_experiment(
                spec,
                artifacts_dir=artifacts_dir,
                runs_root=runs_root,
                device=args.device,
            )
            wall_s = _time.perf_counter() - wall_t0
            row.update(
                {
                    "status": "ok",
                    "T": result.seq_len,
                    "best_val_acc": result.best_val_acc,
                    "best_epoch": result.best_epoch,
                    "final_train_acc": result.final_train_acc,
                    "final_val_acc": result.final_val_acc,
                    "stop_reason": result.stop_reason,
                    "epochs_completed": result.epochs_completed,
                    "early_stopped": result.early_stopped,
                    "wall_s": f"{wall_s:.1f}",
                    "output_dir": str(result.output_dir),
                }
            )
            print(
                f"  OK {spec.run_id} best_val={result.best_val_acc:.4f} "
                f"@ ep {result.best_epoch} stop={result.stop_reason} "
                f"wall={wall_s:.0f}s"
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            row["error"] = err_msg
            with errors_log.open("a", encoding="utf-8") as fp:
                fp.write(f"\n{'=' * 72}\n")
                fp.write(f"run_id={spec.run_id} at {t0.isoformat()}\n")
                fp.write(traceback.format_exc())
            print(f"  FAILED {spec.run_id}: {err_msg}", file=sys.stderr)
            print(f"  Traceback appended to {errors_log}", file=sys.stderr)

        summary_rows.append(row)
        _cleanup_gpu()

    if not tau_json_ok:
        summary_rows.append(
            {
                "run_id": f"{prefix}TauExt",
                "status": "skipped",
                "p": args.pixels_per_step,
                "T": "",
                "lr": 1e-3,
                "lambda_r": 1.0,
                "lambda_z": 1.0,
                "lambda_h": 1.0,
                "pool": "last",
                "tau_source": "extracted",
                "best_val_acc": "",
                "best_epoch": "",
                "final_train_acc": "",
                "final_val_acc": "",
                "stop_reason": "",
                "epochs_completed": "",
                "early_stopped": "",
                "wall_s": "",
                "output_dir": "",
                "error": f"missing tau JSON: {tau_json}",
            }
        )

    summary_path = runs_root / "grid_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=summary_fields, extrasaction="ignore")
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    print("\n" + "=" * 72)
    print("  THESIS GRID SUMMARY")
    print("=" * 72)
    for row in summary_rows:
        bva = row.get("best_val_acc", "")
        bva_s = f"{float(bva):.4f}" if bva != "" else "—"
        print(
            f"{row['run_id']:12} {row['status']:7} "
            f"best_val={bva_s:>6} stop={row.get('stop_reason') or '—'}"
        )
    print(f"\nWrote {summary_path}")
    if errors_log.is_file():
        print(f"Errors (if any): {errors_log}")

    n_failed = sum(1 for r in summary_rows if r.get("status") == "failed")
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

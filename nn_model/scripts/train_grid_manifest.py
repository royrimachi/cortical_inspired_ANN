#!/usr/bin/env python3
"""Train BIO or ART runs from a unified manifest (e.g. grids/final_h512/master_manifest.json)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.manifest_paths import resolve_manifest_path  # noqa: E402
from nn_model.run_layout import is_fashion_run_id, is_random_conn_run_id, pixels_from_run_id  # noqa: E402
from nn_model.thesis_audit import audit_run, expected_cache_path  # noqa: E402

DEFAULT_MANIFEST = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"
DEFAULT_GRID_DIR = ROOT / "runs" / "grids" / "thesis_suite"

_LEGACY_PMNIST = "/artifacts/H512/pmnist"


def _portable_path(raw: str | Path) -> Path:
    return resolve_manifest_path(raw, nn_root=ROOT)


def _validate_manifest_row(r: dict) -> None:
    """Reject manifest rows that would bake wrong cache/artifact paths into config.json."""
    run_id = str(r["run_id"])
    cache_raw = str(r.get("cache_path", ""))
    if _LEGACY_PMNIST in cache_raw.replace("\\", "/"):
        raise ValueError(
            f"{run_id}: manifest cache_path uses legacy H512 folder; "
            "regenerate thesis_manifest.json (build_thesis_manifest.py)"
        )
    if not r.get("cache_path"):
        raise ValueError(f"{run_id}: manifest row missing cache_path")
    cache_p = _portable_path(cache_raw)
    if is_fashion_run_id(run_id) and "pfashion_mnist_cache" not in cache_p.name:
        raise ValueError(f"{run_id}: Fashion run needs pfashion_mnist_cache_*.pt, got {cache_p}")
    p = int(r.get("pixels_per_step", pixels_from_run_id(run_id)))
    exp = expected_cache_path(run_id, p, root=ROOT)
    if cache_p.resolve() != exp.resolve():
        raise ValueError(f"{run_id}: manifest cache_path {cache_p} != expected {exp}")
    if is_random_conn_run_id(run_id):
        art = _portable_path(str(r["artifacts_dir"]))
        if "random_matched" not in art.as_posix():
            raise ValueError(
                f"{run_id}: random_conn artifacts_dir must be random_matched, got {art}"
            )
    phase = str(r["phase"])
    if phase == "ART" and "hidden_size" not in r:
        raise ValueError(
            f"{run_id}: ART manifest row missing hidden_size; regenerate thesis_manifest.json"
        )


def _assert_saved_bio_cache(run_id: str, output_dir: Path) -> None:
    saved = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    saved_cache = str(saved.get("cache_path", ""))
    if _LEGACY_PMNIST in saved_cache.replace("\\", "/"):
        raise RuntimeError(f"{run_id}: saved config.json still has legacy H512 cache")
    if is_fashion_run_id(run_id) and "pfashion_mnist_cache" not in Path(saved_cache).name:
        raise RuntimeError(
            f"{run_id}: config.json cache_path must be Fashion cache, got {saved_cache}"
        )


def _append_error(error_log: Path, run_id: str, exc: Exception) -> None:
    with error_log.open("a", encoding="utf-8") as fp:
        fp.write("\n" + ("=" * 72) + "\n")
        fp.write(f"run_id={run_id}\n")
        fp.write(traceback.format_exc())


def _write_summary(summary_csv: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({k for r in rows for k in r})
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_shard_result(grid_dir: Path, run_id: str, row: dict) -> None:
    shard_path = grid_dir / "task_results" / f"{run_id}.json"
    _atomic_write_text(shard_path, json.dumps(row, indent=2) + "\n")


def _write_shard_error(grid_dir: Path, run_id: str, exc: Exception) -> None:
    err_path = grid_dir / "task_errors" / f"{run_id}.log"
    content = (
        "=" * 72
        + "\n"
        + f"run_id={run_id}\n"
        + f"error={type(exc).__name__}: {exc}\n"
        + traceback.format_exc()
    )
    _atomic_write_text(err_path, content)


def _clear_shard_error(grid_dir: Path, run_id: str) -> None:
    err_path = grid_dir / "task_errors" / f"{run_id}.log"
    if err_path.is_file():
        err_path.unlink(missing_ok=True)


def _print_cuda_diagnostics() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    n = torch.cuda.device_count()
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    vram_gb = props.total_memory / (1024**3)
    print(
        f"CUDA ready: torch={torch.__version__} cuda={torch.version.cuda} "
        f"devices={n} active={dev} ({props.name}, {vram_gb:.1f} GiB)",
        flush=True,
    )


def _estimated_run_weight(r: dict) -> int:
    """Rough relative runtime weight for LPT shard balancing across GPUs."""
    phase = str(r.get("phase", ""))
    p_val = int(r.get("pixels_per_step", r.get("p", 28)))
    if phase == "BIO":
        if p_val == 14:
            return 6
        ct = str(r.get("cell_type", ""))
        if ct.startswith("gru"):
            return 4
        return 3
    return 2 if p_val == 14 else 1


def partition_runs_into_shards(
    indexed_runs: list[tuple[int, dict]],
    num_shards: int,
) -> list[list[tuple[int, dict]]]:
    """Deterministically pack runs into K balanced shards (LPT greedy bin-packing)."""
    k = int(num_shards)
    if k < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    shards: list[list[tuple[int, dict]]] = [[] for _ in range(k)]
    weights = [0] * k

    ordered = sorted(
        indexed_runs,
        key=lambda item: (-_estimated_run_weight(item[1]), item[0]),
    )
    for idx, row in ordered:
        target = min(range(k), key=lambda s: (weights[s], len(shards[s]), s))
        shards[target].append((idx, row))
        weights[target] += _estimated_run_weight(row)

    for shard in shards:
        shard.sort(key=lambda item: item[0])
    return shards


def _parse_indices_spec(spec: str, max_len: int) -> list[int]:
    """Parse comma-separated indices/ranges (e.g. '0,4,10-13') into unique sorted indices."""
    out: list[int] = []
    seen: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if start > end:
                raise ValueError(f"invalid range {part!r}: start > end")
            seq = range(start, end + 1)
        else:
            seq = (int(part),)
        for idx in seq:
            if idx < 0 or idx >= max_len:
                raise ValueError(f"index {idx} out of range [0, {max_len - 1}]")
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
    return out


def _train_bio(r: dict, out_dir: Path, *, device_override: str | None = None) -> dict:

    from nn_model.input_augment import train_augment_from_dict
    from nn_model_biological.common.experiment import RunSpec, run_experiment
    from nn_model_biological.config import BioModelConfig

    run_id = str(r["run_id"])
    runs_root = out_dir.parent
    runs_root.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(
        run_id=str(r["run_id"]),
        run_name=str(r["run_id"]),
        pixels_per_step=int(r["pixels_per_step"]),
        cell_type=str(r["cell_type"]),
        lr=float(r["lr"]),
        lambda_r=float(r["lambda_r"]),
        lambda_z=float(r["lambda_z"]),
        lambda_h=float(r["lambda_h"]),
        readout_pool=str(r["readout_pool"]),
        readout_tail_steps=int(r["readout_tail_steps"]),
        thalamic_targets=tuple(r["input_bins"]),
        readout_bins=tuple(r["readout_bins"]),
        epochs=int(r["epochs"]),
        batch_size=int(r["batch_size"]),
        weight_decay=float(r["weight_decay"]),
        grad_clip_max=float(r["grad_clip_max"]),
        tau_source=str(r["tau_source"]),
        tau_config=_portable_path(r["tau_config"]) if r.get("tau_config") else None,
        early_stop_patience=int(r["early_stop_patience"]),
        early_stop_min_epochs=int(r["early_stop_min_epochs"]),
        early_stop_min_delta=float(r["early_stop_min_delta"]),
        safety_min_epochs=int(r["safety_min_epochs"]),
        safety_memorization_train_acc=float(r["safety_memorization_train_acc"]),
        safety_memorization_gap=float(r["safety_memorization_gap"]),
        safety_val_collapse_acc=float(r["safety_val_collapse_acc"]),
        safety_val_collapse_after_epoch=int(r["safety_val_collapse_after_epoch"]),
        seed=int(r["seed"]),
        checkpoint_every=int(r["checkpoint_every"]),
        save_last_each_epoch=bool(r["save_last_each_epoch"]),
        allow_hparam_override=bool(r["allow_hparam_override"]),
        log_every_batches=int(r["log_every_batches"]),
        max_train_batches=r.get("max_train_batches"),
        max_val_batches=r.get("max_val_batches"),
        tau_uniform_ms=float(r["tau_uniform_ms"]) if r.get("tau_uniform_ms") is not None else None,
        output_dir=out_dir,
        train_augment=train_augment_from_dict(r.get("train_augment")),
    )
    cache_path = _portable_path(str(r["cache_path"]))
    model_cfg_base = BioModelConfig(
        cache_path=cache_path,
        pixels_per_step=int(r["pixels_per_step"]),
        input_dim=int(r.get("input_dim", r["pixels_per_step"])),
    )
    res = run_experiment(
        spec,
        artifacts_dir=_portable_path(str(r["artifacts_dir"])),
        runs_root=runs_root,
        device=device_override or str(r.get("device", "cuda")),
        model_cfg_base=model_cfg_base,
    )
    _assert_saved_bio_cache(run_id, Path(res.output_dir))
    return {
        "status": "ok",
        "best_val_acc": res.best_val_acc,
        "best_epoch": res.best_epoch,
        "final_val_acc": res.final_val_acc,
        "stop_reason": res.stop_reason,
        "epochs_completed": res.epochs_completed,
        "output_dir": str(res.output_dir),
    }


def _train_art(r: dict, out_dir: Path, *, device_override: str | None = None) -> dict:
    from nn_model.benchmark.param_ledger import ledger_artificial
    from nn_model.input_augment import train_augment_from_dict
    from nn_model_artificial.config import RunSpec
    from nn_model_artificial.experiment import run_experiment
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
    from nn_model_artificial.param_match import solve_hidden_size

    model_type = str(r["model_type"])
    p_step = int(r["pixels_per_step"])
    input_dim = int(r.get("input_dim", p_step))
    target_b = int(r["reference_target_B"])
    h = int(r["hidden_size"])
    h_solved, actual, delta = solve_hidden_size(
        target_b, model_type=model_type, input_dim=input_dim
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = (
        BaselineGRUModel(input_dim, h) if model_type == "gru" else BaselineRNNModel(input_dim, h)
    )
    led = ledger_artificial(probe, family=model_type)
    spec = RunSpec(
        run_id=str(r["run_id"]),
        run_name=str(r["run_id"]),
        pixels_per_step=p_step,
        lr=float(r["lr"]),
        epochs=int(r["epochs"]),
        batch_size=int(r["batch_size"]),
        weight_decay=float(r["weight_decay"]),
        grad_clip_max=float(r["grad_clip_max"]),
        seed=int(r["seed"]),
        early_stop_patience=int(r["early_stop_patience"]),
        early_stop_min_epochs=int(r["early_stop_min_epochs"]),
        output_dir=out_dir,
        target_trainable=target_b,
        train_augment=train_augment_from_dict(r.get("train_augment")),
    )
    res = run_experiment(
        spec,
        cache_path=_portable_path(str(r["cache_path"])),
        hidden_size=h,
        reference_trainable=target_b,
        model_type=model_type,
        runs_root=out_dir.parent,
        device=device_override or str(r.get("device", "cuda")),
        param_ledger={
            "match_target": r.get("match_target", "gradient_active_B"),
            "reference_target_B": target_b,
            "hidden_size_manifest": h,
            "solve_hidden_size": {"H": h_solved, "actual": actual, "delta": delta},
            "baseline_probe": led.to_ab_dict(include_storage=True),
        },
    )
    return {
        "status": "ok",
        "baseline_trainable": res.baseline_trainable,
        "param_match_delta": int(res.baseline_trainable) - target_b,
        "best_val_acc": res.best_val_acc,
        "best_epoch": res.best_epoch,
        "final_val_acc": res.final_val_acc,
        "stop_reason": res.stop_reason,
        "epochs_completed": res.epochs_completed,
        "output_dir": str(res.output_dir),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train grid from unified manifest.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--grid-dir", type=Path, default=DEFAULT_GRID_DIR)
    p.add_argument("--only", type=str, default=None)
    p.add_argument(
        "--index",
        type=int,
        action="append",
        default=None,
        help="0-based manifest row index to run (repeatable; e.g. --index $SLURM_ARRAY_TASK_ID).",
    )
    p.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Comma-separated 0-based indices or ranges (e.g. 0,4,10-13).",
    )
    p.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Total number of load-balanced shards (used with --shard-id).",
    )
    p.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="0-based shard index to execute (0 <= shard_id < num_shards).",
    )
    p.add_argument(
        "--print-shards",
        type=int,
        default=None,
        help="Print load-balanced shard assignments for K shards and exit.",
    )
    p.add_argument(
        "--print-manifest-table",
        action="store_true",
        help="Print tab-separated index, run_id, group, phase, p for all manifest rows and exit.",
    )
    p.add_argument(
        "--shard-output",
        action="store_true",
        help="Write per-run JSON/error shards under <grid-dir>/task_results and task_errors "
        "instead of overwriting shared grid_summary.csv (safe for parallel Slurm tasks).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override for all selected runs (e.g. cuda, mps, auto, cpu).",
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail fast (exit 4) if torch.cuda.is_available() is False.",
    )
    p.add_argument(
        "--skip-complete",
        action="store_true",
        help="Skip runs that pass thesis audit (complete + trusted). Default when unset: "
        "only skip if best_model.pt exists (--skip-complete-dumb).",
    )
    p.add_argument(
        "--skip-complete-dumb",
        action="store_true",
        help="Skip when best_model.pt exists without audit (legacy behaviour).",
    )
    p.add_argument(
        "--force-retrain",
        action="store_true",
        help="Train even when audit-complete or best_model.pt exists (overwrites run dir).",
    )
    args = p.parse_args(argv)

    manifest_path = _portable_path(args.manifest)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_runs = list(payload["runs"])

    if args.print_manifest_table:
        for idx, r in enumerate(manifest_runs):
            rid = str(r["run_id"])
            grp = str(r.get("group", "unknown"))
            ph = str(r.get("phase", ""))
            p_val = r.get("p", r.get("pixels_per_step", ""))
            print(f"{idx}\t{rid}\t{grp}\t{ph}\t{p_val}")
        return 0

    selectors_used = sum(
        bool(x) for x in (args.only, args.index is not None, args.indices is not None)
    )
    if selectors_used > 1:
        print("error: use only one of --only, --index, or --indices", file=sys.stderr)
        return 2

    if (args.num_shards is None) != (args.shard_id is None):
        print("error: --num-shards and --shard-id must be provided together", file=sys.stderr)
        return 2
    if args.num_shards is not None:
        if args.num_shards < 1:
            print("error: --num-shards must be >= 1", file=sys.stderr)
            return 2
        if args.shard_id is None or args.shard_id < 0 or args.shard_id >= args.num_shards:
            print(
                f"error: --shard-id {args.shard_id} out of range [0, {args.num_shards - 1}]",
                file=sys.stderr,
            )
            return 2

    selected_runs: list[tuple[int, dict]] = []
    if args.index is not None:
        seen_idx: set[int] = set()
        for idx in args.index:
            if idx < 0 or idx >= len(manifest_runs):
                print(
                    f"error: --index {idx} out of range [0, {len(manifest_runs) - 1}]",
                    file=sys.stderr,
                )
                return 2
            if idx not in seen_idx:
                seen_idx.add(idx)
                selected_runs.append((idx, manifest_runs[idx]))
    elif args.indices is not None:
        try:
            parsed_indices = _parse_indices_spec(args.indices, len(manifest_runs))
        except ValueError as exc:
            print(f"error: invalid --indices: {exc}", file=sys.stderr)
            return 2
        selected_runs = [(idx, manifest_runs[idx]) for idx in parsed_indices]
    elif args.only:
        only_set = {s.strip() for s in args.only.split(",") if s.strip()}
        for idx, r in enumerate(manifest_runs):
            if str(r["run_id"]) in only_set:
                selected_runs.append((idx, r))
    else:
        selected_runs = list(enumerate(manifest_runs))

    if args.print_shards is not None:
        if args.print_shards < 1:
            print("error: --print-shards must be >= 1", file=sys.stderr)
            return 2
        shards = partition_runs_into_shards(selected_runs, args.print_shards)
        for sid, shard in enumerate(shards):
            w = sum(_estimated_run_weight(r) for _, r in shard)
            print(f"Shard {sid} ({len(shard)} runs, weight={w}):")
            for idx, r in shard:
                print(f"  [{idx:2d}] (w={_estimated_run_weight(r)}) {r['run_id']}")
        return 0

    if args.num_shards is not None and args.shard_id is not None:
        shards = partition_runs_into_shards(selected_runs, args.num_shards)
        selected_runs = shards[args.shard_id]
        w = sum(_estimated_run_weight(r) for _, r in selected_runs)
        print(
            f"Shard {args.shard_id}/{args.num_shards}: {len(selected_runs)} run(s), est_weight={w}",
            flush=True,
        )
        if not selected_runs:
            print("Shard has no assigned runs; exiting cleanly.", flush=True)
            return 0

    if args.require_cuda:
        import torch

        if not torch.cuda.is_available():
            print(
                f"error: --require-cuda specified but torch.cuda.is_available() is False "
                f"(torch={torch.__version__}, cuda={torch.version.cuda})",
                file=sys.stderr,
            )
            return 4
        _print_cuda_diagnostics()

    grid_dir = _portable_path(args.grid_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = grid_dir / "grid_summary.csv"
    error_log = grid_dir / "grid_errors.log"

    rows: list[dict] = []

    for idx, r in selected_runs:
        run_id = str(r["run_id"])
        phase = str(r["phase"])
        out_dir = _portable_path(str(r["output_dir"]))
        row: dict = {
            "manifest_index": idx,
            "run_id": run_id,
            "phase": phase,
            "p": r.get("p", r.get("pixels_per_step")),
            "axis_change": r.get("axis_change", ""),
            "status": "pending",
            "output_dir": str(out_dir),
            "best_val_acc": "",
            "best_epoch": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "baseline_trainable": "",
            "param_match_delta": "",
            "error": "",
        }

        if not args.force_retrain and (args.skip_complete or args.skip_complete_dumb):
            should_skip = False
            skip_reason = ""
            if args.skip_complete and not args.skip_complete_dumb:
                audit = audit_run(run_id, root=ROOT, manifest_row=r)
                if audit.skip_training:
                    should_skip = True
                    skip_reason = "audit complete"
                    if audit.val_acc is not None:
                        row["best_val_acc"] = audit.val_acc
                    if audit.best_epoch is not None:
                        row["best_epoch"] = audit.best_epoch
                elif audit.status == "untrusted":
                    print(
                        f"will retrain (untrusted): {run_id} — {'; '.join(audit.issues)}",
                        flush=True,
                    )
            elif (out_dir / "best_model.pt").is_file():
                should_skip = True
                skip_reason = "best_model.pt present"
            if should_skip:
                print(f"skip ({skip_reason}): {run_id}", flush=True)
                row["status"] = "skipped"
                if args.shard_output:
                    _write_shard_result(grid_dir, run_id, row)
                    _clear_shard_error(grid_dir, run_id)
                rows.append(row)
                continue

        try:
            _validate_manifest_row(r)
            print(f"training [{idx}] {run_id} -> {out_dir}", flush=True)
            if phase == "BIO":
                row.update(_train_bio(r, out_dir, device_override=args.device))
            elif phase == "ART":
                row.update(_train_art(r, out_dir, device_override=args.device))
            else:
                raise ValueError(f"unknown phase {phase}")
            if args.shard_output:
                _clear_shard_error(grid_dir, run_id)
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            if args.shard_output:
                _write_shard_error(grid_dir, run_id, exc)
            else:
                _append_error(error_log, run_id, exc)

        if args.shard_output:
            _write_shard_result(grid_dir, run_id, row)
        rows.append(row)

    if not rows:
        print("error: no runs matched", file=sys.stderr)
        return 2

    if not args.shard_output:
        _write_summary(summary_csv, rows)
    return 0 if all(r["status"] in ("ok", "skipped") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Train the full artificial grid (p × A/B × GRU/RNN) without biological run refs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_NN_MODEL_ROOT / "src"))

MatchLabel = Literal["A", "B"]
ModelType = Literal["gru", "rnn"]

MATCH_TO_TARGET = {
    "A": "trainable_A",
    "B": "gradient_active_B",
}


@dataclass
class GridJob:
    pixels_per_step: int
    match: MatchLabel
    model_type: ModelType
    param_match_target: str
    match_target_count: int
    epochs: int
    hidden_size: int
    baseline_trainable: int
    param_match_delta: int
    runs_root: Path


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _rel(path: Path, *, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _resolve_artifacts(raw: str | None) -> Path:
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (_NN_MODEL_ROOT / p).resolve()
        else:
            p = p.resolve()
    else:
        p = (_NN_MODEL_ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"artifacts_dir not found: {p}")
    return p


def _cache_path(artifacts_dir: Path, p: int) -> Path:
    cache = artifacts_dir / f"pmnist_cache_p{p}.pt"
    if not cache.is_file():
        raise FileNotFoundError(f"missing cache: {cache}")
    return cache


def _plan_jobs(
    *,
    artifacts_dir: Path,
    pixels_steps: list[int],
    matches: list[MatchLabel],
    model_types: list[ModelType],
    epochs_a: int,
    epochs_b: int,
    run_date: str,
) -> tuple[list[GridJob], dict[str, dict[str, int]]]:
    from nn_model.benchmark.artificial_layout import checkpoint_root
    from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts, match_target_count
    from nn_model_artificial.param_match import solve_hidden_size

    ledger_by_p: dict[str, dict[str, int]] = {}
    jobs: list[GridJob] = []

    for p in pixels_steps:
        led = cortical_ledger_from_artifacts(artifacts_dir, pixels_per_step=p)
        ledger_by_p[str(p)] = {
            "trainable_A": int(led.trainable),
            "gradient_active_B": int(led.gradient_active),
            "A_minus_B": int(led.trainable - led.gradient_active),
        }
        for match in matches:
            target_key = MATCH_TO_TARGET[match]
            target = match_target_count(led, target_key)
            epochs = int(epochs_a if match == "A" else epochs_b)
            for model_type in model_types:
                h, actual, delta = solve_hidden_size(
                    target,
                    model_type=model_type,
                    input_dim=p,
                )
                jobs.append(
                    GridJob(
                        pixels_per_step=p,
                        match=match,
                        model_type=model_type,
                        param_match_target=target_key,
                        match_target_count=int(target),
                        epochs=epochs,
                        hidden_size=int(h),
                        baseline_trainable=int(actual),
                        param_match_delta=int(actual - target),
                        runs_root=checkpoint_root(model_type, match, p, run_date),
                    )
                )
    return jobs, ledger_by_p


def _train_one(
    job: GridJob,
    *,
    artifacts_dir: Path,
    cache_path: Path,
    ref_ledger_dict: dict[str, Any],
    lr: float,
    batch_size: int,
    weight_decay: float,
    grad_clip_max: float,
    early_stop_patience: int,
    early_stop_min_epochs: int,
    seed: int,
    device: str | None,
) -> dict[str, Any]:
    from nn_model.benchmark.gpu_cleanup import release_gpu_memory
    from nn_model_artificial.config import RunSpec
    from nn_model_artificial.device import resolve_device
    from nn_model_artificial.experiment import run_experiment
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
    from nn_model.benchmark.param_ledger import ledger_artificial

    p = job.pixels_per_step
    h = job.hidden_size
    num_classes = 10

    if job.model_type == "gru":
        probe = BaselineGRUModel(p, h, num_classes=num_classes)
    else:
        probe = BaselineRNNModel(p, h, num_classes=num_classes)
    art_ledger = ledger_artificial(probe, family=job.model_type)

    clip = grad_clip_max
    if job.model_type == "rnn" and clip <= 0:
        clip = 10.0

    job.runs_root.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(
        run_id=f"art_{job.model_type}_p{p}_{job.match}",
        pixels_per_step=p,
        lr=lr,
        epochs=job.epochs,
        batch_size=batch_size,
        weight_decay=weight_decay,
        grad_clip_max=clip,
        seed=seed,
        reference_run_dir=None,
        target_trainable=job.match_target_count,
        run_name=f"EXP_art_p{p}_{job.match}_{job.model_type}",
        early_stop_patience=early_stop_patience,
        early_stop_min_epochs=early_stop_min_epochs,
    )

    try:
        result = run_experiment(
            spec,
            cache_path=cache_path,
            hidden_size=h,
            reference_trainable=job.match_target_count,
            model_type=job.model_type,
            runs_root=job.runs_root,
            device=resolve_device(device),
            param_ledger={
                "reference": ref_ledger_dict,
                "baseline": art_ledger.to_ab_dict(),
                "param_match_target": job.param_match_target,
                "match_target_count": job.match_target_count,
            },
        )
        return {
            "status": "completed",
            "pixels_per_step": p,
            "match": job.match,
            "param_match_target": job.param_match_target,
            "match_target_count": job.match_target_count,
            "model_type": job.model_type,
            "hidden_size": h,
            "baseline_trainable": int(result.baseline_trainable),
            "param_match_delta": int(result.baseline_trainable - result.reference_trainable),
            "epochs": job.epochs,
            "epochs_completed": int(result.epochs_completed),
            "stop_reason": result.stop_reason,
            "best_val_acc": float(result.best_val_acc),
            "best_epoch": int(result.best_epoch),
            "output_dir": str(result.output_dir),
            "runs_root": str(job.runs_root),
        }
    finally:
        release_gpu_memory()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-dir", type=str, default=None)
    ap.add_argument("--pixels-per-step", type=str, default="16,28")
    ap.add_argument("--match", type=str, default="A,B", help="Comma list: A, B")
    ap.add_argument("--model-type", type=str, default="gru,rnn")
    ap.add_argument("--epochs-a", type=int, required=True)
    ap.add_argument("--epochs-b", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip-max", type=float, default=0.0,
                     help="GRU default; RNN auto-set to 10.0 if 0")
    ap.add_argument("--early-stop-patience", type=int, default=20)
    ap.add_argument("--early-stop-min-epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--run-date", type=str, default=None, help="YYYYMMDD tag for output paths")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_date = args.run_date or datetime.now(timezone.utc).strftime("%Y%m%d")
    artifacts_dir = _resolve_artifacts(args.artifacts_dir)
    pixels_steps = [int(x) for x in _parse_csv(args.pixels_per_step)]
    matches = [x.upper() for x in _parse_csv(args.match)]  # type: ignore[assignment]
    model_types = _parse_csv(args.model_type)  # type: ignore[assignment]

    for m in matches:
        if m not in MATCH_TO_TARGET:
            raise SystemExit(f"invalid match {m!r}; use A and/or B")
    for mt in model_types:
        if mt not in ("gru", "rnn"):
            raise SystemExit(f"invalid model-type {mt!r}")

    jobs, ledger_by_p = _plan_jobs(
        artifacts_dir=artifacts_dir,
        pixels_steps=pixels_steps,
        matches=matches,  # type: ignore[arg-type]
        model_types=model_types,  # type: ignore[arg-type]
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        run_date=run_date,
    )

    print(f"artifacts_dir: {artifacts_dir}", flush=True)
    print(f"run_date: {run_date}  jobs: {len(jobs)}", flush=True)
    for job in jobs:
        print(
            f"  p={job.pixels_per_step} {job.match} {job.model_type}: "
            f"target={job.match_target_count:,} H={job.hidden_size} epochs={job.epochs} "
            f"-> {job.runs_root.relative_to(_NN_MODEL_ROOT)}",
            flush=True,
        )

    if args.dry_run:
        manifest_path = _NN_MODEL_ROOT / "runs" / "artificial" / f"grid_manifest_{run_date}.json"
        print(f"\nDry run OK. Would write manifest -> {manifest_path.relative_to(_NN_MODEL_ROOT)}")
        return 0

    from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts

    run_entries: list[dict[str, Any]] = []
    failed = 0

    for i, job in enumerate(jobs, start=1):
        print(
            f"\n=== Job {i}/{len(jobs)}: p={job.pixels_per_step} {job.match} {job.model_type} ===",
            flush=True,
        )
        cache_path = _cache_path(artifacts_dir, job.pixels_per_step)
        ref_ledger = cortical_ledger_from_artifacts(
            artifacts_dir, pixels_per_step=job.pixels_per_step
        ).to_ab_dict()
        try:
            entry = _train_one(
                job,
                artifacts_dir=artifacts_dir,
                cache_path=cache_path,
                ref_ledger_dict=ref_ledger,
                lr=args.lr,
                batch_size=args.batch_size,
                weight_decay=args.weight_decay,
                grad_clip_max=args.grad_clip_max,
                early_stop_patience=args.early_stop_patience,
                early_stop_min_epochs=args.early_stop_min_epochs,
                seed=args.seed,
                device=args.device,
            )
            entry["output_dir"] = _rel(Path(entry["output_dir"]), root=_NN_MODEL_ROOT)
            entry["runs_root"] = _rel(job.runs_root, root=_NN_MODEL_ROOT)
            run_entries.append(entry)
            print(
                f"  done best_val={entry.get('best_val_acc', 0):.4f} "
                f"@ ep {entry.get('best_epoch', '?')} -> {entry['output_dir']}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            run_entries.append(
                {
                    "status": "failed",
                    "pixels_per_step": job.pixels_per_step,
                    "match": job.match,
                    "model_type": job.model_type,
                    "param_match_target": job.param_match_target,
                    "match_target_count": job.match_target_count,
                    "hidden_size": job.hidden_size,
                    "epochs": job.epochs,
                    "runs_root": _rel(job.runs_root, root=_NN_MODEL_ROOT),
                    "error": repr(exc),
                }
            )
            print(f"  FAILED: {exc!r}", file=sys.stderr, flush=True)

    manifest: dict[str, Any] = {
        "schema": "artificial_grid_v1",
        "run_date": run_date,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": _rel(artifacts_dir, root=_NN_MODEL_ROOT),
        "ledger_by_p": ledger_by_p,
        "training": {
            "epochs_a": args.epochs_a,
            "epochs_b": args.epochs_b,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "weight_decay": args.weight_decay,
            "grad_clip_max": args.grad_clip_max,
            "grad_clip_rnn_auto": 10.0,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_epochs": args.early_stop_min_epochs,
            "seed": args.seed,
            "device": args.device,
        },
        "runs": run_entries,
        "summary": {
            "total": len(jobs),
            "completed": sum(1 for r in run_entries if r.get("status") == "completed"),
            "failed": failed,
        },
    }

    manifest_path = _NN_MODEL_ROOT / "runs" / "artificial" / f"grid_manifest_{run_date}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote manifest -> {manifest_path.relative_to(_NN_MODEL_ROOT)}", flush=True)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

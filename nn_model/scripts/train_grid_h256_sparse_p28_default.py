#!/usr/bin/env python3
"""Default-tau H256 sparse p28 grid: 2 biological + 2 artificial C-matched jobs."""

from __future__ import annotations

import csv
import json
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts, ledger_artificial
from nn_model_artificial.config import RunSpec as ArtRunSpec
from nn_model_artificial.experiment import run_experiment as run_art_experiment
from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
from nn_model_artificial.param_match import solve_hidden_size
from nn_model_biological.common.experiment import RunSpec as BioRunSpec
from nn_model_biological.common.experiment import run_experiment as run_bio_experiment

ROOT = Path(__file__).resolve().parents[1]
ART = (ROOT.parent / "cortical_v2_prep" / "artifacts").resolve()
H256_SPARSE = (ART / "H256_within_fixedk_pure").resolve()
CACHE_P28 = H256_SPARSE / "pmnist_cache_p28.pt"
RUNS = (ROOT / "runs").resolve()
RUNS_BIO = (RUNS / "biological").resolve()
RUNS_ART = (RUNS / "artificial").resolve()
GRID_ROOT = (RUNS / "grid_h256_sparse_p28_default").resolve()
GRID_ROOT.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = GRID_ROOT / "grid_manifest_h256_sparse_p28_default.json"
SUMMARY_CSV = GRID_ROOT / "grid_summary.csv"
ERROR_LOG = GRID_ROOT / "grid_errors.log"
C_TARGETS_JSON = RUNS_BIO / "c_trainable_nnz_targets_h256_sparse_p28.json"


@dataclass(frozen=True)
class BioJob:
    family_dir: str
    cell_type: str
    lr: float
    grad_clip: float

    @property
    def run_id(self) -> str:
        return f"{self.cell_type}_H256_p28_fixedk_pure_defaulttau"

    @property
    def run_group_dir(self) -> Path:
        return RUNS_BIO / self.family_dir / "H256_p28_fixedk_pure_defaulttau"

    @property
    def run_dir(self) -> Path:
        return self.run_group_dir / self.run_id


BIO_JOBS = [
    BioJob("gru", "gru_bio", 1e-3, 0.0),
    BioJob("rnnfull", "rnn_bio_full", 5e-3, 10.0),
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _is_completed(run_dir: Path) -> bool:
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = _read_json(cfg_path)
    except Exception:
        return False
    return bool(cfg.get("finished_at")) and bool(cfg.get("stop_reason"))


def _is_partial(run_dir: Path) -> bool:
    if not run_dir.is_dir():
        return False
    has_metrics = (run_dir / "metrics.csv").is_file()
    has_periodic = any((run_dir / "checkpoints").glob("epoch_*.pt"))
    return has_metrics or has_periodic


def _latest_periodic(run_dir: Path) -> str | None:
    ckpts = sorted((run_dir / "checkpoints").glob("epoch_*.pt"))
    return ckpts[-1].name if ckpts else None


def _bio_state_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job in BIO_JOBS:
        run_dir = job.run_dir
        if _is_completed(run_dir):
            state, action = "completed", "skip"
        elif _is_partial(run_dir):
            state, action = "partial", "resume_periodic"
        else:
            state, action = "pending", "new"
        rows.append(
            {
                "run_id": job.run_id,
                "family": job.family_dir,
                "H_tag": "H256",
                "cell_type": job.cell_type,
                "tau_mode": "defaulttau",
                "state": state,
                "action": action,
                "run_dir": str(run_dir),
                "latest_periodic": _latest_periodic(run_dir),
            }
        )
    return rows


def _append_error(run_id: str, exc: Exception) -> None:
    with ERROR_LOG.open("a", encoding="utf-8") as fp:
        fp.write(f"\n{'=' * 72}\n")
        fp.write(f"{_utc_now()} run_id={run_id}\n")
        fp.write(traceback.format_exc())


def _compute_c_targets() -> dict[str, int]:
    rows: list[dict[str, Any]] = []
    out: dict[str, int] = {}
    for job in BIO_JOBS:
        led = cortical_ledger_from_artifacts(
            H256_SPARSE, pixels_per_step=28, cell_type=job.cell_type
        )
        cval = int(led.gradient_active)
        key = job.family_dir
        out[key] = cval
        rows.append(
            {
                "family": key,
                "H_tag": "H256",
                "artifacts_dir": str(H256_SPARSE),
                "cell_type": job.cell_type,
                "pixels_per_step": 28,
                "C_trainable_nnz": cval,
                "ledger_family": led.family,
                "breakdown": led.breakdown,
            }
        )
    _write_json(
        C_TARGETS_JSON,
        {
            "generated_at": _utc_now(),
            "definition": "C_trainable_nnz := gradient_active_B from param ledger on H256_within_fixedk_pure.",
            "rows": rows,
        },
    )
    return out


def _run_bio_jobs(state_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for job in BIO_JOBS:
        state = next(r for r in state_rows if r["run_id"] == job.run_id)
        action = str(state["action"])
        row: dict[str, Any] = {
            "phase": "biological",
            "run_id": job.run_id,
            "status": "skipped" if action == "skip" else "pending",
            "action": action,
            "family": job.family_dir,
            "H_tag": "H256",
            "tau_mode": "defaulttau",
            "cell_type": job.cell_type,
            "output_dir": str(job.run_dir),
            "best_val_acc": "",
            "best_epoch": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "error": "",
        }
        if action == "skip":
            cfg = _read_json(job.run_dir / "config.json")
            row.update(
                {
                    "best_val_acc": cfg.get("best_val_acc", ""),
                    "best_epoch": cfg.get("best_epoch", ""),
                    "stop_reason": cfg.get("stop_reason", ""),
                    "epochs_completed": cfg.get("epochs_completed", ""),
                }
            )
            summary.append(row)
            continue

        spec = BioRunSpec(
            run_id=job.run_id,
            run_name=job.run_id,
            pixels_per_step=28,
            cell_type=job.cell_type,
            lr=job.lr,
            lambda_r=1.0,
            lambda_z=1.0,
            lambda_h=1.0,
            epochs=200,
            batch_size=64,
            grad_clip_max=job.grad_clip,
            tau_source="builtin",
            tau_config=None,
            early_stop_patience=10,
            early_stop_min_epochs=25,
            seed=0,
        )
        try:
            if action == "resume_periodic":
                res = run_bio_experiment(
                    spec,
                    artifacts_dir=H256_SPARSE,
                    resume_run_dir=job.run_dir,
                    resume_checkpoint="periodic",
                    device="cuda",
                )
            else:
                job.run_group_dir.mkdir(parents=True, exist_ok=True)
                res = run_bio_experiment(
                    spec,
                    artifacts_dir=H256_SPARSE,
                    runs_root=job.run_group_dir,
                    device="cuda",
                )
            row.update(
                {
                    "status": "ok",
                    "output_dir": str(res.output_dir),
                    "best_val_acc": res.best_val_acc,
                    "best_epoch": res.best_epoch,
                    "final_val_acc": res.final_val_acc,
                    "stop_reason": res.stop_reason,
                    "epochs_completed": res.epochs_completed,
                }
            )
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            _append_error(job.run_id, exc)
        summary.append(row)
    return summary


def _run_art_jobs(c_targets: dict[str, int]) -> list[dict[str, Any]]:
    jobs = [
        ("gru", c_targets["gru"]),
        ("rnn", c_targets["rnnfull"]),
    ]
    summary: list[dict[str, Any]] = []
    for model_type, target in jobs:
        run_id = f"art_{model_type}_H256_p28_C_h256_sparse"
        run_group_dir = RUNS_ART / model_type / "C" / "H256_p28_fixedk_pure_sparse"
        run_dir = run_group_dir / run_id
        row: dict[str, Any] = {
            "phase": "artificial",
            "run_id": run_id,
            "status": "pending",
            "action": "new",
            "family": model_type,
            "H_tag": "H256",
            "tau_mode": "",
            "cell_type": "",
            "output_dir": str(run_dir),
            "best_val_acc": "",
            "best_epoch": "",
            "final_val_acc": "",
            "stop_reason": "",
            "epochs_completed": "",
            "error": "",
        }
        if _is_completed(run_dir):
            row["status"] = "skipped"
            cfg = _read_json(run_dir / "config.json")
            row.update(
                {
                    "best_val_acc": cfg.get("best_val_acc", ""),
                    "best_epoch": cfg.get("best_epoch", ""),
                    "stop_reason": cfg.get("stop_reason", ""),
                    "epochs_completed": cfg.get("epochs_completed", ""),
                }
            )
            summary.append(row)
            continue

        h, _actual, _delta = solve_hidden_size(target, model_type=model_type, input_dim=28)
        probe = BaselineGRUModel(28, h) if model_type == "gru" else BaselineRNNModel(28, h)
        led = ledger_artificial(probe, family=model_type)
        spec = ArtRunSpec(
            run_id=run_id,
            run_name=run_id,
            pixels_per_step=28,
            lr=1e-3,
            epochs=200,
            batch_size=64,
            weight_decay=0.01,
            grad_clip_max=10.0 if model_type == "rnn" else 0.0,
            early_stop_patience=10,
            early_stop_min_epochs=25,
            seed=0,
            target_trainable=target,
        )
        try:
            run_group_dir.mkdir(parents=True, exist_ok=True)
            res = run_art_experiment(
                spec,
                cache_path=CACHE_P28,
                hidden_size=h,
                reference_trainable=target,
                model_type=model_type,  # type: ignore[arg-type]
                runs_root=run_group_dir,
                device="cuda",
                param_ledger={
                    "match": "C_trainable_nnz",
                    "target": target,
                    "baseline": led.to_ab_dict(include_storage=True),
                },
            )
            row.update(
                {
                    "status": "ok",
                    "output_dir": str(res.output_dir),
                    "best_val_acc": res.best_val_acc,
                    "best_epoch": res.best_epoch,
                    "final_val_acc": res.final_val_acc,
                    "stop_reason": res.stop_reason,
                    "epochs_completed": res.epochs_completed,
                }
            )
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            _append_error(run_id, exc)
        summary.append(row)
    return summary


def _write_grid_summary(all_rows: list[dict[str, Any]]) -> None:
    if not all_rows:
        return
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)


def main() -> int:
    if not H256_SPARSE.is_dir():
        raise FileNotFoundError(f"missing H256 sparse artifacts: {H256_SPARSE}")
    if not CACHE_P28.is_file():
        raise FileNotFoundError(f"missing p28 cache: {CACHE_P28}")

    state_rows = _bio_state_rows()
    _write_json(
        MANIFEST_PATH,
        {
            "generated_at": _utc_now(),
            "policy": "skip_completed_resume_partial_from_periodic",
            "rows": state_rows,
        },
    )

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(_run_bio_jobs(state_rows))
    c_targets = _compute_c_targets()
    all_rows.extend(_run_art_jobs(c_targets))
    _write_grid_summary(all_rows)
    return 0 if all(r["status"] in {"ok", "skipped"} for r in all_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""V2 training checkpoints and resume with strict config parity."""

from __future__ import annotations

import csv
import json
import logging
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn

from nn_model_biological.config import BioModelConfig
from nn_model_biological.common.eval import load_run_config

if TYPE_CHECKING:
    from nn_model_biological.common.experiment import RunSpec

log = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 1
ResumeMode = Literal["continue", "warm_start"]
ResumeCheckpointKind = Literal["auto", "best", "last", "periodic"]


class ResumeParityError(ValueError):
    """CLI or run parameters disagree with the source run config."""


def _norm_path(p: str | Path | None) -> str | None:
    if p is None:
        return None
    return str(Path(p).expanduser().resolve())


def parity_snapshot_from_raw(raw: dict[str, Any], cfg: BioModelConfig) -> dict[str, Any]:
    cell = raw.get("cell", {})
    if not isinstance(cell, dict):
        cell = {}
    return {
        "cache_path": _norm_path(raw.get("cache_path") or cfg.resolve_cache_path()),
        "pixels_per_step": int(raw.get("pixels_per_step", cfg.pixels_per_step)),
        "cell_type": str(raw.get("cell_type", cell.get("cell_type", cfg.cell.cell_type))),
        "readout_pool": str(raw.get("readout_pool", cfg.readout_pool)),
        "readout_tail_steps": int(raw.get("readout_tail_steps", cfg.readout_tail_steps)),
        "lambda_r": float(cell.get("lambda_r", cfg.cell.lambda_r)),
        "lambda_z": float(cell.get("lambda_z", cfg.cell.lambda_z)),
        "lambda_h": float(cell.get("lambda_h", cfg.cell.lambda_h)),
        "lambda_rec": float(cell.get("lambda_rec", cell.get("lambda_h", cfg.cell.lambda_rec))),
        "tau_source": str(raw.get("tau_source", "builtin")),
        "tau_config": _norm_path(raw.get("tau_config")),
        "batch_size": int(raw.get("batch_size", cfg.batch_size)),
        "seed": int(raw.get("seed", 0)),
        "lr": float(raw.get("lr", cfg.lr)),
        "weight_decay": float(raw.get("weight_decay", cfg.weight_decay)),
        "grad_clip_max": float(raw.get("grad_clip_max", cfg.grad_clip_max)),
    }


def parity_snapshot_from_spec(spec: "RunSpec", cfg: BioModelConfig) -> dict[str, Any]:
    return {
        "cache_path": _norm_path(cfg.resolve_cache_path()),
        "pixels_per_step": int(spec.pixels_per_step),
        "cell_type": str(spec.cell_type),
        "readout_pool": str(spec.readout_pool),
        "readout_tail_steps": int(spec.readout_tail_steps),
        "lambda_r": float(spec.lambda_r),
        "lambda_z": float(spec.lambda_z),
        "lambda_h": float(spec.lambda_h),
        "lambda_rec": float(spec.lambda_h),
        "tau_source": str(spec.tau_source),
        "tau_config": _norm_path(spec.tau_config),
        "batch_size": int(spec.batch_size),
        "seed": int(spec.seed),
        "lr": float(spec.lr),
        "weight_decay": float(spec.weight_decay),
        "grad_clip_max": float(cfg.grad_clip_max),
    }


def validate_resume_parity(
    source: dict[str, Any],
    requested: dict[str, Any],
    *,
    mode: ResumeMode,
    allow_hparam_override: bool = False,
) -> None:
    """Fail fast with a field diff when resume conditions do not match."""
    keys_always = (
        "cache_path",
        "pixels_per_step",
        "cell_type",
        "readout_pool",
        "readout_tail_steps",
        "lambda_r",
        "lambda_z",
        "lambda_h",
        "lambda_rec",
        "tau_source",
        "tau_config",
        "batch_size",
        "seed",
        "grad_clip_max",
    )
    keys_hparam = ("lr", "weight_decay")
    diffs: list[str] = []
    for key in keys_always:
        if source.get(key) != requested.get(key):
            diffs.append(f"  {key}: source={source.get(key)!r} requested={requested.get(key)!r}")
    if mode == "continue" or not allow_hparam_override:
        for key in keys_hparam:
            if source.get(key) != requested.get(key):
                diffs.append(f"  {key}: source={source.get(key)!r} requested={requested.get(key)!r}")
    if diffs:
        raise ResumeParityError(
            "Resume parity check failed — training conditions must match the source run:\n"
            + "\n".join(diffs)
        )


def run_spec_from_saved_config(
    raw: dict[str, Any],
    cfg: BioModelConfig,
    *,
    target_epochs: int,
    output_dir: Path | None = None,
) -> "RunSpec":
    from nn_model_biological.common.experiment import RunSpec
    tau_cfg = raw.get("tau_config")
    return RunSpec(
        run_id=str(raw.get("run_id", "single")),
        pixels_per_step=int(raw.get("pixels_per_step", cfg.pixels_per_step)),
        lr=float(raw.get("lr", cfg.lr)),
        readout_pool=raw.get("readout_pool", cfg.readout_pool),  # type: ignore[arg-type]
        readout_tail_steps=int(raw.get("readout_tail_steps", cfg.readout_tail_steps)),
        epochs=int(target_epochs),
        batch_size=int(raw.get("batch_size", cfg.batch_size)),
        weight_decay=float(raw.get("weight_decay", cfg.weight_decay)),
        grad_clip_max=float(raw.get("grad_clip_max", cfg.grad_clip_max)),
        lambda_r=float(cfg.cell.lambda_r),
        lambda_z=float(cfg.cell.lambda_z),
        lambda_h=float(cfg.cell.lambda_h),
        seed=int(raw.get("seed", 0)),
        output_dir=output_dir,
        tau_source=raw.get("tau_source", "builtin"),  # type: ignore[arg-type]
        tau_config=Path(tau_cfg).expanduser().resolve() if tau_cfg else None,
        cell_type=str(raw.get("cell_type", cfg.cell.cell_type)),
    )


def parse_metrics_last_epoch(metrics_path: Path) -> int:
    """Return the last epoch integer recorded in metrics.csv."""
    metrics_path = Path(metrics_path).resolve()
    if not metrics_path.is_file():
        return 0
    last_epoch = 0
    with metrics_path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            return 0
        for row in reader:
            if not row.get("epoch", "").strip():
                continue
            try:
                last_epoch = int(float(row["epoch"]))
            except (ValueError, KeyError):
                continue
    return last_epoch


def metrics_has_rows(metrics_path: Path) -> bool:
    return parse_metrics_last_epoch(metrics_path) >= 0 and Path(metrics_path).is_file()


def resolve_checkpoint_path(
    run_dir: Path,
    kind: ResumeCheckpointKind | str | Path = "auto",
) -> Path:
    run_dir = Path(run_dir).expanduser().resolve()
    if isinstance(kind, Path) or (
        isinstance(kind, str) and kind not in ("auto", "best", "last", "periodic")
    ):
        path = Path(kind).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing checkpoint {path}")
        return path

    k = str(kind)
    ckpt_dir = run_dir / "checkpoints"
    if k == "auto":
        periodic = sorted(ckpt_dir.glob("epoch_*.pt")) if ckpt_dir.is_dir() else []
        if periodic:
            return periodic[-1]
        last_p = run_dir / "last_model.pt"
        if last_p.is_file():
            return last_p
        best_p = run_dir / "best_model.pt"
        if best_p.is_file():
            return best_p
        raise FileNotFoundError(f"no checkpoint found under {run_dir}")
    if k == "periodic":
        periodic = sorted(ckpt_dir.glob("epoch_*.pt")) if ckpt_dir.is_dir() else []
        if not periodic:
            raise FileNotFoundError(f"no periodic checkpoint in {ckpt_dir}")
        return periodic[-1]
    if k == "last":
        path = run_dir / "last_model.pt"
    elif k == "best":
        path = run_dir / "best_model.pt"
    else:
        raise ValueError(f"unknown checkpoint kind {kind!r}")
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint {path}")
    return path


def load_checkpoint_file(path: Path, *, weights_only: bool = False) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    try:
        obj = torch.load(path, map_location="cpu", weights_only=weights_only)
    except Exception:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"checkpoint must be a dict, got {type(obj)}")
    return obj


def is_full_checkpoint(ckpt: dict[str, Any]) -> bool:
    return "format_version" in ckpt and "model" in ckpt


def extract_model_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    if is_full_checkpoint(ckpt):
        model = ckpt["model"]
        if not isinstance(model, dict):
            raise TypeError("checkpoint['model'] must be a state_dict")
        return model
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt  # type: ignore[return-value]
    raise TypeError(
        "Unrecognized checkpoint format: expected full bundle or plain state_dict"
    )


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: dict[str, Any] | None) -> None:
    if not rng_state:
        return
    if "torch" in rng_state and rng_state["torch"] is not None:
        torch.set_rng_state(rng_state["torch"])
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def build_checkpoint_bundle(
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_acc: float,
    best_epoch: int,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_acc": float(best_val_acc),
        "best_epoch": int(best_epoch),
        "rng_state": capture_rng_state(),
    }


def save_last_model(output_dir: Path, model: nn.Module) -> None:
    torch.save(model.state_dict(), Path(output_dir) / "last_model.pt")


def save_periodic_checkpoint(
    output_dir: Path,
    *,
    epoch: int,
    checkpoint_every: int,
    bundle: dict[str, Any],
) -> Path:
    """Write epoch_K.pt and delete epoch_{K-checkpoint_every}.pt (single active file)."""
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    ckpt_dir = Path(output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"epoch_{epoch:04d}.pt"
    torch.save(bundle, path)
    prev_epoch = epoch - checkpoint_every
    if prev_epoch > 0:
        prev_path = ckpt_dir / f"epoch_{prev_epoch:04d}.pt"
        if prev_path.is_file():
            prev_path.unlink()
            log.info("pruned checkpoint %s", prev_path.name)
    for other in ckpt_dir.glob("epoch_*.pt"):
        if other != path:
            other.unlink()
            log.info("pruned stale checkpoint %s", other.name)
    return path


def load_weights_and_optimizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: Path,
) -> tuple[int | None, float | None, int | None, bool]:
    """Load model weights; restore optimizer if present. Returns epoch, best_acc, best_ep, cold_start."""
    ckpt = load_checkpoint_file(checkpoint_path)
    state = extract_model_state_dict(ckpt)
    model.load_state_dict(state, strict=True)

    ckpt_epoch: int | None = None
    best_val_acc: float | None = None
    best_epoch: int | None = None
    cold_start = True

    if is_full_checkpoint(ckpt):
        ckpt_epoch = int(ckpt.get("epoch", 0))
        best_val_acc = float(ckpt.get("best_val_acc", 0.0))
        best_epoch = int(ckpt.get("best_epoch", ckpt_epoch))
        restore_rng_state(ckpt.get("rng_state"))
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                cold_start = False
            except Exception as e:
                log.warning("Could not restore optimizer state: %s", e)
                cold_start = True

    if cold_start:
        warnings.warn(
            "Resume: no optimizer state in checkpoint; AdamW moments reset (cold-start). "
            "Training dynamics may differ briefly from an uninterrupted run.",
            stacklevel=2,
        )
        log.warning(
            "Resume: no optimizer state in checkpoint; AdamW moments reset (cold-start)."
        )

    return ckpt_epoch, best_val_acc, best_epoch, cold_start


def prepare_resume_context(
    spec: "RunSpec",
    *,
    init_from_run: Path | None = None,
    resume_run_dir: Path | None = None,
    resume_checkpoint: ResumeCheckpointKind | str | Path = "auto",
    allow_hparam_override: bool = False,
) -> tuple["RunSpec", BioModelConfig, dict[str, Any], Path, Path, ResumeMode]:
    """Resolve resume/warm-start: rehydrate spec+config, validate parity, pick checkpoint."""
    if resume_run_dir is not None and init_from_run is not None:
        raise ValueError("Specify only one of resume_run_dir or init_from_run")

    if resume_run_dir is not None:
        mode: ResumeMode = "continue"
        source_dir = Path(resume_run_dir).expanduser().resolve()
        output_dir = Path(spec.output_dir).resolve() if spec.output_dir else source_dir
        if output_dir != source_dir:
            raise ValueError(
                "continue mode requires output_dir to match resume_run_dir "
                f"({source_dir}), got {output_dir}"
            )
    elif init_from_run is not None:
        mode = "warm_start"
        source_dir = Path(init_from_run).expanduser().resolve()
        if spec.output_dir is None:
            raise ValueError("warm_start requires --output-dir or --runs-root for a new run dir")
        output_dir = Path(spec.output_dir).expanduser().resolve()
    else:
        raise ValueError("resume_run_dir or init_from_run required")

    cfg, raw = load_run_config(source_dir)
    source_parity = parity_snapshot_from_raw(raw, cfg)

    requested_spec = run_spec_from_saved_config(
        raw,
        cfg,
        target_epochs=spec.epochs,
        output_dir=output_dir,
    )
    requested_spec = replace(
        requested_spec,
        checkpoint_every=spec.checkpoint_every,
        save_last_each_epoch=spec.save_last_each_epoch,
        allow_hparam_override=allow_hparam_override,
        max_train_batches=spec.max_train_batches,
        max_val_batches=spec.max_val_batches,
        log_every_batches=spec.log_every_batches,
        run_name=spec.run_name,
    )
    if mode == "warm_start" and spec.run_id != "single":
        requested_spec = replace(requested_spec, run_id=spec.run_id)

    cfg = replace(
        cfg,
        epochs=spec.epochs,
        grad_clip_max=requested_spec.grad_clip_max,
    )
    requested_parity = parity_snapshot_from_spec(requested_spec, cfg)
    validate_resume_parity(
        source_parity,
        requested_parity,
        mode=mode,
        allow_hparam_override=allow_hparam_override,
    )

    ckpt_path = resolve_checkpoint_path(source_dir, resume_checkpoint)
    return requested_spec, cfg, raw, output_dir, ckpt_path, mode


def write_resume_meta(
    output_dir: Path,
    *,
    mode: ResumeMode,
    source_dir: Path,
    checkpoint_path: Path,
    global_epoch: int,
    cold_start: bool,
) -> None:
    meta = {
        "resume_mode": mode,
        "source_run_dir": str(source_dir.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "global_epoch": int(global_epoch),
        "optimizer_cold_start": bool(cold_start),
    }
    (Path(output_dir) / "resume_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

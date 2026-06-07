"""V2 experiment runner: per-run dirs, metrics.csv, checkpoints."""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nn_model.tau_config import resolve_tau_ms
from nn_model.input_augment import TrainAugmentSpec, apply_train_augment
from nn_model_biological.config import ReadoutPool, TauSource, BioCellConfig, BioModelConfig
from nn_model_biological.common.data import PMNISTCache, load_pmnist_cache, make_loaders
from nn_model_biological.common.device import batch_to_device, resolve_device, seed_all, seed_gatekeeper
from nn_model_biological.common.task_model import PMNISTBioModel

log = logging.getLogger(__name__)

METRICS_HEADER = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]

# Run 0 gatekeeper (M2-proven fast overfit)
GATE_PIXELS_PER_STEP = 16
GATE_BATCH_SIZE = 16
GATE_LR = 1e-2
GATE_STEPS = 2000
GATE_WEIGHT_DECAY = 0.0
GATE_TARGET_ACC_STRICT = 0.90
GATE_TARGET_ACC_GRID = 0.25
GATE_READOUT_POOL: ReadoutPool = "last"


@dataclass(frozen=True)
class RunSpec:
    """One training experiment (grid row or single CLI run)."""

    run_id: str = "single"
    pixels_per_step: int = 16
    lr: float = 1e-3
    readout_pool: ReadoutPool = "last"
    readout_tail_steps: int = 5
    epochs: int = 5
    batch_size: int = 64
    weight_decay: float = 0.01
    grad_clip_max: float = 0.0
    lambda_r: float = 1.0
    lambda_z: float = 1.0
    lambda_h: float = 1.0
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    seed: int = 0
    log_every_batches: int = 50
    output_dir: Path | None = None
    run_name: str | None = None
    tau_config: Path | None = None
    tau_source: TauSource = "builtin"
    early_stop_patience: int = 20
    early_stop_min_epochs: int = 25
    early_stop_min_delta: float = 0.001
    safety_min_epochs: int = 25
    safety_memorization_train_acc: float = 0.98
    safety_memorization_gap: float = 0.12
    safety_val_collapse_acc: float = 0.12
    safety_val_collapse_after_epoch: int = 10
    cell_type: str = "gru_bio"
    checkpoint_every: int = 50
    save_last_each_epoch: bool = True
    allow_hparam_override: bool = False
    thalamic_targets: tuple[str, ...] | None = None
    readout_bins: tuple[str, ...] | None = None
    tau_uniform_ms: float | None = None
    train_augment: TrainAugmentSpec | None = None


StopReason = Literal[
    "completed",
    "early_stop_patience",
    "memorization_gap",
    "val_collapse",
    "non_finite",
]


@dataclass
class RunResult:
    run_id: str
    output_dir: Path
    seq_len: int
    input_dim: int
    best_val_acc: float
    best_epoch: int
    final_train_acc: float
    final_val_acc: float
    stop_reason: str = "completed"
    epochs_completed: int = 0
    early_stopped: bool = False


def make_run_dir(
    runs_root: Path,
    spec: RunSpec,
    *,
    lr: float,
    pool: str,
) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    name = spec.run_name or (
        f"EXP_{ts}_p{spec.pixels_per_step}_lr{lr:g}_pool{pool}"
    )
    out = runs_root / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def _config_to_jsonable(cfg: BioModelConfig, spec: RunSpec, extra: dict[str, Any]) -> dict[str, Any]:
    d = asdict(cfg)
    d["cell"] = asdict(cfg.cell)
    for k, v in d.items():
        if isinstance(v, Path):
            d[k] = str(v)
    d["cell"] = {k: str(v) if isinstance(v, Path) else v for k, v in d["cell"].items()}
    d["cell_type"] = str(cfg.cell.cell_type)
    ct = str(cfg.cell.cell_type)
    if ct == "rnn_bio":
        d["cell"]["recurrence_mode"] = "pc"
    elif ct == "rnn_bio_full":
        d["cell"]["recurrence_mode"] = "full"
    d["run_id"] = spec.run_id
    d["seed"] = int(spec.seed)
    if spec.train_augment is not None and spec.train_augment.is_active():
        d["train_augment"] = spec.train_augment.to_dict()
    d.update(extra)
    return d


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == y).float().mean().item())


def _fmt_metric(x: float | None) -> str:
    if x is None:
        return ""
    return f"{float(x):.6f}"


def _append_metrics_row(
    path: Path,
    *,
    epoch: int,
    train_loss: float | None,
    train_acc: float | None,
    val_loss: float | None,
    val_acc: float | None,
    write_header: bool = False,
) -> None:
    new_file = write_header or not path.is_file()
    with path.open("a", newline="") as fp:
        w = csv.writer(fp)
        if new_file:
            w.writerow(METRICS_HEADER)
        w.writerow(
            [
                epoch,
                _fmt_metric(train_loss),
                _fmt_metric(train_acc),
                _fmt_metric(val_loss),
                _fmt_metric(val_acc),
            ]
        )


@torch.no_grad()
def evaluate_loader(
    model: PMNISTBioModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Validation pass; always under ``torch.no_grad()`` (no graph / allocator churn)."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        logits = model(u)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            log.warning("non-finite val loss at batch %d; skipping", bi)
            continue
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return total_loss / max(n, 1), total_acc / max(n, 1)


def train_epoch(
    model: PMNISTBioModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    cfg: BioModelConfig,
    *,
    epoch_idx: int,
    max_batches: int | None = None,
    log_every_batches: int = 50,
    train_augment: TrainAugmentSpec | None = None,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        if train_augment is not None and train_augment.is_active():
            u = apply_train_augment(
                u, train_augment, pixels_per_step=cfg.pixels_per_step
            )
        optimizer.zero_grad(set_to_none=True)
        logits = model(u)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            log.warning(
                "non-finite train loss epoch %d batch %d; skipping step",
                epoch_idx,
                bi,
            )
            continue
        loss.backward()
        _stabilize_elman_grads(model)
        if cfg.grad_clip_max > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_max)
        optimizer.step()
        model.thalamus.clamp_masked_weights()
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
        if log_every_batches > 0 and (bi + 1) % log_every_batches == 0:
            print(
                f"  epoch {epoch_idx} batch {bi + 1} "
                f"loss={float(loss.item()):.4f} acc={_accuracy(logits, y):.3f}"
            )
    return total_loss / max(n, 1), total_acc / max(n, 1)


def print_run_banner(spec: RunSpec, output_dir: Path, cache: PMNISTCache) -> None:
    sep = "=" * 72
    print(sep)
    print(f"  RUN {spec.run_id}  ->  {output_dir}")
    print(
        f"  p={cache.pixels_per_step} T={cache.seq_len} D={cache.input_dim} "
        f"lr={spec.lr} pool={spec.readout_pool} epochs={spec.epochs}"
    )
    if spec.thalamic_targets is not None:
        print(f"  thalamic_targets={list(spec.thalamic_targets)}")
    if spec.readout_bins is not None:
        print(f"  readout_bins={list(spec.readout_bins)}")
    print(sep)


def run_experiment(
    spec: RunSpec,
    *,
    artifacts_dir: Path,
    runs_root: Path | None = None,
    device: torch.device | str | None = None,
    model_cfg_base: BioModelConfig | None = None,
    resume_run_dir: Path | None = None,
    init_from_run: Path | None = None,
    resume_checkpoint: str | Path = "auto",
) -> RunResult:
    from nn_model_biological.common import checkpoint as ckpt_mod

    dev = resolve_device(str(device) if device is not None else None)
    resume_mode: str | None = None
    source_run_dir: Path | None = None
    resume_ckpt_path: Path | None = None
    saved_raw: dict[str, Any] | None = None
    rehydrated_cfg: BioModelConfig | None = None

    if resume_run_dir is not None or init_from_run is not None:
        spec, rehydrated_cfg, saved_raw, output_dir, resume_ckpt_path, resume_mode = (
            ckpt_mod.prepare_resume_context(
                spec,
                resume_run_dir=resume_run_dir,
                init_from_run=init_from_run,
                resume_checkpoint=resume_checkpoint,
                allow_hparam_override=spec.allow_hparam_override,
            )
        )
        source_run_dir = Path(
            resume_run_dir if resume_run_dir is not None else init_from_run
        ).resolve()
        artifacts_dir = rehydrated_cfg.cell.artifacts_dir

    seed_all(int(spec.seed))

    if rehydrated_cfg is not None:
        cache_path = rehydrated_cfg.resolve_cache_path()
    elif model_cfg_base is not None and model_cfg_base.cache_path is not None:
        cache_path = model_cfg_base.resolve_cache_path()
    else:
        cache_path = artifacts_dir / f"pmnist_cache_p{spec.pixels_per_step}.pt"
    cache_path = Path(cache_path).resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(f"missing cache {cache_path}")

    cache = load_pmnist_cache(cache_path, map_location="cpu")

    if resume_run_dir is None and init_from_run is None:
        if spec.output_dir is not None:
            output_dir = Path(spec.output_dir).resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            root = runs_root or (
                Path(__file__).resolve().parents[2] / "runs" / "biological_experiments"
            )
            output_dir = make_run_dir(root, spec, lr=spec.lr, pool=spec.readout_pool)

    metrics_path = output_dir / "metrics.csv"
    continuing = resume_mode == "continue"
    if continuing:
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"continue mode requires existing metrics.csv at {metrics_path}"
            )
    elif metrics_path.is_file():
        metrics_path.unlink()

    # Builtin runs must not pick up PARTI_TAU_M_JSON; only *_TauExt uses the JSON path.
    tau_cfg_for_resolve = (
        spec.tau_config if spec.tau_source == "extracted" else None
    )
    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=tau_cfg_for_resolve,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    if spec.tau_uniform_ms is not None:
        u = float(spec.tau_uniform_ms)
        tau_pc = tau_pv = tau_sst = tau_vip = u
    tau_ms = {
        "PC": tau_pc,
        "PV": tau_pv,
        "SST": tau_sst,
        "VIP": tau_vip,
    }
    from nn_model_biological.config import CellType

    ct: CellType = spec.cell_type  # type: ignore[assignment]
    pre_clip = 8.0 if ct in ("rnn_bio", "rnn_bio_full") else None
    enforce_plastic_dale, share_stack = _gru_variant_flags(ct)
    cell_cfg = BioCellConfig(
        artifacts_dir=artifacts_dir.resolve(),
        cell_type=ct,
        lambda_r=spec.lambda_r,
        lambda_z=spec.lambda_z,
        lambda_h=spec.lambda_h,
        lambda_rec=spec.lambda_h,
        bias_rec_init=0.0,
        pre_tanh_clip=pre_clip,
        tau_config=spec.tau_config.resolve() if spec.tau_config is not None else None,
        enforce_plastic_dale=enforce_plastic_dale,
        share_recurrent_stack_across_gates=share_stack,
    )
    if rehydrated_cfg is not None:
        base = rehydrated_cfg
        cell_cfg = rehydrated_cfg.cell
        ct = rehydrated_cfg.cell.cell_type  # type: ignore[assignment]
    else:
        base = model_cfg_base or BioModelConfig()
    grad_clip = float(spec.grad_clip_max)
    if ct in ("rnn_bio", "rnn_bio_full"):
        if grad_clip <= 0:
            grad_clip = 10.0
    io_overrides: dict[str, Any] = {}
    if spec.thalamic_targets is not None:
        io_overrides["thalamic_targets"] = spec.thalamic_targets
    if spec.readout_bins is not None:
        io_overrides["readout_bins"] = spec.readout_bins
    cfg = replace(
        base,
        cell=cell_cfg,
        input_dim=cache.input_dim,
        pixels_per_step=cache.pixels_per_step,
        cache_path=cache_path,
        readout_pool=spec.readout_pool,
        readout_tail_steps=spec.readout_tail_steps,
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        grad_clip_max=grad_clip,
        batch_size=spec.batch_size,
        epochs=spec.epochs,
        **io_overrides,
    )

    started = datetime.now(timezone.utc).isoformat()
    config_extra: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seq_len": cache.seq_len,
        "device": str(dev),
        "started_at": started,
        "tau_source": spec.tau_source,
        "tau_config": str(spec.tau_config) if spec.tau_config is not None else None,
        "tau_uniform_ms": spec.tau_uniform_ms,
        "tau_ms": tau_ms,
        "checkpoint_every": spec.checkpoint_every,
    }
    if resume_mode == "warm_start" and source_run_dir is not None:
        config_extra["init_from_run"] = str(source_run_dir)
        config_extra["init_checkpoint"] = str(resume_ckpt_path)
    if continuing and saved_raw is not None:
        config_extra["started_at"] = saved_raw.get("started_at", started)
        config_extra["resumed_at"] = started
    if not continuing:
        config_payload = _config_to_jsonable(cfg, spec, config_extra)
        (output_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2), encoding="utf-8"
        )

    print_run_banner(spec, output_dir, cache)
    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device=dev)
    train_loader, val_loader, _test_loader = make_loaders(
        cache,
        batch_size=cfg.batch_size,
        device=dev,
        seed=int(spec.seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    ckpt_epoch: int | None = None
    ckpt_best_acc: float | None = None
    ckpt_best_ep: int | None = None
    cold_start = True
    if resume_ckpt_path is not None:
        ckpt_epoch, ckpt_best_acc, ckpt_best_ep, cold_start = ckpt_mod.load_weights_and_optimizer(
            model, optimizer, resume_ckpt_path
        )
        if source_run_dir is not None:
            ckpt_mod.write_resume_meta(
                output_dir,
                mode=resume_mode,  # type: ignore[arg-type]
                source_dir=source_run_dir,
                checkpoint_path=resume_ckpt_path,
                global_epoch=int(ckpt_epoch or 0),
                cold_start=cold_start,
            )

    last_completed = (
        ckpt_mod.parse_metrics_last_epoch(metrics_path) if continuing else 0
    )
    if continuing:
        start_epoch = last_completed + 1
        if ckpt_epoch is not None and ckpt_epoch > last_completed:
            start_epoch = ckpt_epoch + 1
    else:
        start_epoch = 1

    if start_epoch > spec.epochs:
        log.info(
            "Already completed %d epochs (target %d); nothing to train",
            last_completed,
            spec.epochs,
        )
        best_val_acc = float(saved_raw.get("best_val_acc", 0.0)) if saved_raw else 0.0
        best_epoch = int(saved_raw.get("best_epoch", 0)) if saved_raw else 0
        return RunResult(
            run_id=spec.run_id,
            output_dir=output_dir,
            seq_len=cache.seq_len,
            input_dim=cache.input_dim,
            best_val_acc=best_val_acc,
            best_epoch=best_epoch,
            final_train_acc=0.0,
            final_val_acc=best_val_acc,
            stop_reason="completed",
            epochs_completed=last_completed,
            early_stopped=False,
        )

    if continuing:
        best_val_acc = float(saved_raw.get("best_val_acc", 0.0)) if saved_raw else 0.0
        best_epoch = int(saved_raw.get("best_epoch", 0)) if saved_raw else 0
        if ckpt_best_acc is not None:
            best_val_acc = max(best_val_acc, float(ckpt_best_acc))
        if ckpt_best_ep is not None:
            best_epoch = int(ckpt_best_ep)
        final_val_acc = best_val_acc
    else:
        val_loss0, val_acc0 = evaluate_loader(
            model,
            val_loader,
            criterion,
            dev,
            max_batches=spec.max_val_batches,
        )
        _append_metrics_row(
            metrics_path,
            epoch=0,
            train_loss=None,
            train_acc=None,
            val_loss=val_loss0,
            val_acc=val_acc0,
            write_header=not metrics_path.is_file(),
        )
        print(f"  epoch 0 (baseline) val_loss={val_loss0:.4f} val_acc={val_acc0:.4f}")
        best_val_acc = val_acc0
        best_epoch = 0
        final_val_acc = val_acc0

    final_train_acc = 0.0
    epochs_without_improve = 0
    stop_reason: StopReason | None = None
    last_epoch = last_completed

    if continuing:
        print(
            f"  resume continue from epoch {start_epoch} "
            f"(last_completed={last_completed}, cold_start={cold_start})"
        )

    for epoch in range(start_epoch, spec.epochs + 1):
        last_epoch = epoch
        tr_loss, tr_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            dev,
            cfg,
            epoch_idx=epoch,
            max_batches=spec.max_train_batches,
            log_every_batches=spec.log_every_batches,
            train_augment=spec.train_augment,
        )
        val_loss, val_acc = evaluate_loader(
            model,
            val_loader,
            criterion,
            dev,
            max_batches=spec.max_val_batches,
        )
        _append_metrics_row(
            metrics_path,
            epoch=epoch,
            train_loss=tr_loss,
            train_acc=tr_acc,
            val_loss=val_loss,
            val_acc=val_acc,
        )
        final_train_acc = tr_acc
        final_val_acc = val_acc
        print(
            f"  epoch {epoch}/{spec.epochs} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc + spec.early_stop_min_delta:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            meta = {"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss}
            (output_dir / "best_meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            print(f"  >>> saved best_model.pt val_acc={val_acc:.4f}")
        else:
            epochs_without_improve += 1

        if spec.save_last_each_epoch:
            ckpt_mod.save_last_model(output_dir, model)

        if spec.checkpoint_every > 0 and epoch % spec.checkpoint_every == 0:
            bundle = ckpt_mod.build_checkpoint_bundle(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_val_acc=best_val_acc,
                best_epoch=best_epoch,
            )
            ckpt_mod.save_periodic_checkpoint(
                output_dir,
                epoch=epoch,
                checkpoint_every=spec.checkpoint_every,
                bundle=bundle,
            )

        if not math.isfinite(tr_loss) or not math.isfinite(val_loss):
            stop_reason = "non_finite"
            print(f"  >>> stop: {stop_reason} at epoch {epoch}")
            break

        if epoch >= spec.safety_val_collapse_after_epoch and val_acc < spec.safety_val_collapse_acc:
            stop_reason = "val_collapse"
            print(f"  >>> stop: {stop_reason} val_acc={val_acc:.4f} at epoch {epoch}")
            break

        if epoch >= spec.safety_min_epochs:
            gap = tr_acc - val_acc
            if (
                tr_acc >= spec.safety_memorization_train_acc
                and gap >= spec.safety_memorization_gap
            ):
                stop_reason = "memorization_gap"
                print(
                    f"  >>> stop: {stop_reason} train_acc={tr_acc:.4f} "
                    f"val_acc={val_acc:.4f} gap={gap:.4f} at epoch {epoch}"
                )
                break

        if (
            epoch >= spec.early_stop_min_epochs
            and epochs_without_improve >= spec.early_stop_patience
        ):
            stop_reason = "early_stop_patience"
            print(
                f"  >>> stop: {stop_reason} after {epochs_without_improve} "
                f"epochs without val improvement at epoch {epoch}"
            )
            break

    if stop_reason is None:
        stop_reason = "completed"

    finished = datetime.now(timezone.utc).isoformat()
    early_stopped = stop_reason != "completed"
    if continuing and saved_raw is not None:
        config_payload = dict(saved_raw)
        config_payload.update(_config_to_jsonable(cfg, spec, config_extra))
    else:
        config_payload = _config_to_jsonable(cfg, spec, config_extra)
    config_payload["best_val_acc"] = best_val_acc
    config_payload["best_epoch"] = best_epoch
    config_payload["finished_at"] = finished
    config_payload["stop_reason"] = stop_reason
    config_payload["epochs_completed"] = last_epoch
    config_payload["early_stopped"] = early_stopped
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    return RunResult(
        run_id=spec.run_id,
        output_dir=output_dir,
        seq_len=cache.seq_len,
        input_dim=cache.input_dim,
        best_val_acc=best_val_acc,
        best_epoch=best_epoch,
        final_train_acc=final_train_acc,
        final_val_acc=final_val_acc,
        stop_reason=stop_reason,
        epochs_completed=last_epoch,
        early_stopped=early_stopped,
    )


def _stabilize_elman_grads(model: PMNISTBioModel) -> None:
    """Ungated tanh can blow up b_rec grads through BPTT; keep readout/thalamus updates sane."""
    from nn_model_biological.rnn_bio.cell import CorticalElmanCell

    if not isinstance(model.cell, CorticalElmanCell):
        return
    if model.cell.b_rec.grad is not None:
        model.cell.b_rec.grad.zero_()


def gatekeeper_target_for_cell(cell_type: str) -> float:
    """Elman lacks reset gates; single-batch strict overfit (0.90) is GRU-bio diagnostic only."""
    if str(cell_type).startswith("rnn_bio"):
        return GATE_TARGET_ACC_GRID
    return GATE_TARGET_ACC_STRICT


def _gru_variant_flags(cell_type: str) -> tuple[bool, bool]:
    ct = str(cell_type)
    if ct == "gru_bio_no_dale_plastic":
        return False, False
    if ct == "gru_bio_shared_weff":
        return True, True
    return True, False


def run_gatekeeper(
    *,
    artifacts_dir: Path,
    device: torch.device | str | None = None,
    steps: int | None = None,
    max_steps: int | None = None,
    target_acc: float | None = None,
    lr: float | None = None,
    seed: int = 0,
    log_every: int = 50,
    cell_type: str = "gru_bio",
    grad_clip_max: float = 0.0,
    pixels_per_step: int | None = None,
) -> dict[str, object]:
    """Single-batch overfit: fixed first 16 train samples, run until target or max_steps."""
    step_cap = int(max_steps if max_steps is not None else (steps if steps is not None else GATE_STEPS))
    lr_val = float(GATE_LR if lr is None else lr)
    log_n = max(1, int(log_every))
    p_gate = int(GATE_PIXELS_PER_STEP if pixels_per_step is None else pixels_per_step)

    seed_gatekeeper(int(seed))
    dev = resolve_device(str(device) if device is not None else None)
    cache_path = artifacts_dir / f"pmnist_cache_p{p_gate}.pt"
    if not cache_path.is_file():
        return {"passed": False, "error": f"missing {cache_path}"}

    cache = load_pmnist_cache(cache_path, map_location="cpu")
    from nn_model_biological.config import CellType

    ct: CellType = cell_type  # type: ignore[assignment]
    target = float(
        gatekeeper_target_for_cell(ct) if target_acc is None else target_acc
    )
    clip = float(grad_clip_max)
    if ct.startswith("rnn_bio") and clip <= 0:
        clip = 0.0
    pre_clip: float | None = 8.0 if ct.startswith("rnn_bio") else None
    enforce_plastic_dale, share_stack = _gru_variant_flags(ct)
    cell_cfg = BioCellConfig(
        artifacts_dir=artifacts_dir.resolve(),
        cell_type=ct,
        lambda_rec=1.0,
        bias_rec_init=0.0,
        pre_tanh_clip=pre_clip,
        enforce_plastic_dale=enforce_plastic_dale,
        share_recurrent_stack_across_gates=share_stack,
    )
    gk_lr = lr_val
    if ct.startswith("rnn_bio"):
        gk_lr = max(lr_val, 0.03)
    cfg = BioModelConfig(
        cell=cell_cfg,
        input_dim=cache.input_dim,
        pixels_per_step=cache.pixels_per_step,
        cache_path=cache_path,
        readout_pool=GATE_READOUT_POOL,
        batch_size=GATE_BATCH_SIZE,
        lr=gk_lr,
        weight_decay=GATE_WEIGHT_DECAY,
        grad_clip_max=clip,
    )
    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device=dev)
    model.train()
    u = cache.train_u[:GATE_BATCH_SIZE].to(dev)
    y = cache.train_y[:GATE_BATCH_SIZE].to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=gk_lr)
    crit = nn.CrossEntropyLoss()
    loss_finite = True
    final_acc = 0.0
    final_loss = float("nan")
    steps_used = 0
    acc_trace: list[float] = []

    t0 = time.perf_counter()
    for step in range(step_cap):
        opt.zero_grad(set_to_none=True)
        logits = model(u)
        loss = crit(logits, y)
        if not torch.isfinite(loss):
            loss_finite = False
            steps_used = step + 1
            break
        loss.backward()
        _stabilize_elman_grads(model)
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        model.thalamus.clamp_masked_weights()
        final_loss = float(loss.item())
        final_acc = float((logits.argmax(1) == y).float().mean().item())
        steps_used = step + 1
        acc_trace.append(final_acc)
        if (step + 1) % log_n == 0 or step == 0:
            print(
                f"  gatekeeper step {step + 1}/{step_cap}: "
                f"loss={final_loss:.4f} acc={final_acc:.3f}"
            )
        if final_acc >= target:
            break

    elapsed = time.perf_counter() - t0
    passed = loss_finite and final_acc >= target
    print(
        f"  gatekeeper p={p_gate} T={cache.seq_len} steps={steps_used}/{step_cap} lr={lr_val:g} "
        f"acc={final_acc:.3f} finite={loss_finite} time={elapsed:.1f}s "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return {
        "p": p_gate,
        "T": cache.seq_len,
        "D": cache.input_dim,
        "loss_finite": loss_finite,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_used": steps_used,
        "max_steps": step_cap,
        "lr": lr_val,
        "acc_trace_tail": acc_trace[-10:],
        "elapsed_s": elapsed,
        "passed": passed,
    }

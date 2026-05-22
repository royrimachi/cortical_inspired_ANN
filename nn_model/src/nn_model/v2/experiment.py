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
from nn_model.v2.config import ReadoutPool, TauSource, V2CellConfig, V2ModelConfig
from nn_model.v2.data import PMNISTCache, load_pmnist_cache, make_loaders
from nn_model.v2.device import batch_to_device, resolve_device, seed_all, seed_gatekeeper
from nn_model.v2.task_model import PMNISTV2Model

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


def _config_to_jsonable(cfg: V2ModelConfig, spec: RunSpec, extra: dict[str, Any]) -> dict[str, Any]:
    d = asdict(cfg)
    d["cell"] = asdict(cfg.cell)
    for k, v in d.items():
        if isinstance(v, Path):
            d[k] = str(v)
    d["cell"] = {k: str(v) if isinstance(v, Path) else v for k, v in d["cell"].items()}
    d["run_id"] = spec.run_id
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
    model: PMNISTV2Model,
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
    model: PMNISTV2Model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    cfg: V2ModelConfig,
    *,
    epoch_idx: int,
    max_batches: int | None = None,
    log_every_batches: int = 50,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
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
    print(sep)


def run_experiment(
    spec: RunSpec,
    *,
    artifacts_dir: Path,
    runs_root: Path | None = None,
    device: torch.device | str | None = None,
    model_cfg_base: V2ModelConfig | None = None,
) -> RunResult:
    seed_all(int(spec.seed))
    dev = resolve_device(str(device) if device is not None else None)

    cache_path = artifacts_dir / f"pmnist_cache_p{spec.pixels_per_step}.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"missing cache {cache_path}")

    cache = load_pmnist_cache(cache_path, map_location="cpu")

    if spec.output_dir is not None:
        output_dir = Path(spec.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        root = runs_root or (Path(__file__).resolve().parents[2] / "runs" / "v2_experiments")
        output_dir = make_run_dir(root, spec, lr=spec.lr, pool=spec.readout_pool)

    metrics_path = output_dir / "metrics.csv"
    if metrics_path.is_file():
        metrics_path.unlink()

    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=spec.tau_config,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    tau_ms = {
        "PC": tau_pc,
        "PV": tau_pv,
        "SST": tau_sst,
        "VIP": tau_vip,
    }
    cell_cfg = V2CellConfig(
        artifacts_dir=artifacts_dir.resolve(),
        lambda_r=spec.lambda_r,
        lambda_z=spec.lambda_z,
        lambda_h=spec.lambda_h,
        tau_config=spec.tau_config.resolve() if spec.tau_config is not None else None,
    )
    base = model_cfg_base or V2ModelConfig()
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
        grad_clip_max=spec.grad_clip_max,
        batch_size=spec.batch_size,
        epochs=spec.epochs,
    )

    started = datetime.now(timezone.utc).isoformat()
    config_payload = _config_to_jsonable(
        cfg,
        spec,
        {
            "output_dir": str(output_dir),
            "seq_len": cache.seq_len,
            "device": str(dev),
            "started_at": started,
            "tau_source": spec.tau_source,
            "tau_config": str(spec.tau_config) if spec.tau_config is not None else None,
            "tau_ms": tau_ms,
        },
    )
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    print_run_banner(spec, output_dir, cache)
    model = PMNISTV2Model.from_artifacts(artifacts_dir, cfg, device=dev)
    train_loader, val_loader, _test_loader = make_loaders(
        cache, batch_size=cfg.batch_size, device=dev
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    # Epoch 0: uninitialized val baseline (no_grad frees allocator before training)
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
        write_header=True,
    )
    print(f"  epoch 0 (baseline) val_loss={val_loss0:.4f} val_acc={val_acc0:.4f}")

    best_val_acc = val_acc0
    best_epoch = 0
    final_train_acc = 0.0
    final_val_acc = val_acc0
    epochs_without_improve = 0
    stop_reason: StopReason | None = None
    last_epoch = 0

    for epoch in range(1, spec.epochs + 1):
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


def run_gatekeeper(
    *,
    artifacts_dir: Path,
    device: torch.device | str | None = None,
    steps: int | None = None,
    max_steps: int | None = None,
    target_acc: float = GATE_TARGET_ACC_STRICT,
    lr: float | None = None,
    seed: int = 0,
    log_every: int = 50,
) -> dict[str, object]:
    """Single-batch overfit: fixed first 16 train samples, run until target or max_steps."""
    step_cap = int(max_steps if max_steps is not None else (steps if steps is not None else GATE_STEPS))
    lr_val = float(GATE_LR if lr is None else lr)
    log_n = max(1, int(log_every))

    seed_gatekeeper(int(seed))
    dev = resolve_device(str(device) if device is not None else None)
    cache_path = artifacts_dir / f"pmnist_cache_p{GATE_PIXELS_PER_STEP}.pt"
    if not cache_path.is_file():
        return {"passed": False, "error": f"missing {cache_path}"}

    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cell_cfg = V2CellConfig(artifacts_dir=artifacts_dir.resolve())
    cfg = V2ModelConfig(
        cell=cell_cfg,
        input_dim=cache.input_dim,
        pixels_per_step=cache.pixels_per_step,
        cache_path=cache_path,
        readout_pool=GATE_READOUT_POOL,
        batch_size=GATE_BATCH_SIZE,
        lr=lr_val,
        weight_decay=GATE_WEIGHT_DECAY,
    )
    model = PMNISTV2Model.from_artifacts(artifacts_dir, cfg, device=dev)
    model.train()
    u = cache.train_u[:GATE_BATCH_SIZE].to(dev)
    y = cache.train_y[:GATE_BATCH_SIZE].to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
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
        if final_acc >= float(target_acc):
            break

    elapsed = time.perf_counter() - t0
    passed = loss_finite and final_acc >= target_acc
    print(
        f"  gatekeeper p={GATE_PIXELS_PER_STEP} steps={steps_used}/{step_cap} lr={lr_val:g} "
        f"acc={final_acc:.3f} finite={loss_finite} time={elapsed:.1f}s "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return {
        "p": GATE_PIXELS_PER_STEP,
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

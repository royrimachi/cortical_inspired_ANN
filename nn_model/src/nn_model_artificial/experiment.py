"""Artificial baseline experiment runner (isolated from nn_model_biological)."""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nn_model_artificial.config import ArtificialModelConfig, RunSpec
from nn_model.input_augment import TrainAugmentSpec, apply_train_augment
from nn_model_artificial.data import (
    PMNISTCache,
    load_pmnist_cache,
    loader_contract_summary,
    make_loaders,
)
from nn_model_artificial.device import batch_to_device, resolve_device, seed_all
from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
from nn_model_artificial.param_match import ModelType

log = logging.getLogger(__name__)

METRICS_HEADER = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]


@dataclass
class RunResult:
    run_id: str
    output_dir: Path
    seq_len: int
    input_dim: int
    hidden_size: int
    best_val_acc: float
    best_epoch: int
    final_train_acc: float
    final_val_acc: float
    reference_trainable: int
    baseline_trainable: int
    stop_reason: str = "completed"
    epochs_completed: int = 0
    early_stopped: bool = False


StopReason = Literal[
    "completed",
    "early_stop_patience",
    "memorization_gap",
    "val_collapse",
    "non_finite",
]


def make_run_dir(
    runs_root: Path,
    spec: RunSpec,
    *,
    lr: float,
    model_type: str = "gru",
) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = f"artificial_{model_type}"
    name = spec.run_name or f"EXP_{ts}_p{spec.pixels_per_step}_lr{lr:g}_{tag}"
    out = runs_root / name
    out.mkdir(parents=True, exist_ok=True)
    return out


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
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[float, float]:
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
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    cfg: ArtificialModelConfig,
    *,
    epoch_idx: int,
    max_batches: int | None = None,
    log_every_batches: int = 50,
    train_augment: TrainAugmentSpec | None = None,
    pixels_per_step: int | None = None,
) -> tuple[float, float]:
    model.train()
    p_step = int(pixels_per_step if pixels_per_step is not None else cfg.input_dim)
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        if train_augment is not None and train_augment.is_active():
            u = apply_train_augment(u, train_augment, pixels_per_step=p_step)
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


def _build_baseline(
    model_type: ModelType,
    input_dim: int,
    hidden_size: int,
    num_classes: int,
) -> nn.Module:
    if model_type == "gru":
        return BaselineGRUModel(input_dim, hidden_size, num_classes=num_classes)
    return BaselineRNNModel(input_dim, hidden_size, num_classes=num_classes)


def run_experiment(
    spec: RunSpec,
    *,
    cache_path: Path,
    hidden_size: int,
    reference_trainable: int,
    model_type: ModelType = "gru",
    runs_root: Path | None = None,
    device: torch.device | str | None = None,
    cfg_base: ArtificialModelConfig | None = None,
    param_ledger: dict | None = None,
) -> RunResult:
    """Train matched GRU/RNN baseline with V2-matched RNG + loader protocol."""
    seed_all(int(spec.seed))
    dev = resolve_device(str(device) if device is not None else None)

    cache = load_pmnist_cache(cache_path, map_location="cpu")

    if spec.output_dir is not None:
        output_dir = Path(spec.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        root = runs_root or (Path(__file__).resolve().parents[2] / "runs" / "artificial_gru")
        output_dir = make_run_dir(root, spec, lr=spec.lr, model_type=model_type)

    metrics_path = output_dir / "metrics.csv"
    if metrics_path.is_file():
        metrics_path.unlink()

    cfg = replace(
        cfg_base or ArtificialModelConfig(),
        input_dim=cache.input_dim,
        hidden_size=int(hidden_size),
        cache_path=Path(cache_path).resolve(),
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        grad_clip_max=spec.grad_clip_max,
        batch_size=spec.batch_size,
        epochs=spec.epochs,
    )

    from nn_model_artificial.param_match import count_trainable_parameters

    model = _build_baseline(
        model_type, cfg.input_dim, cfg.hidden_size, cfg.num_classes
    ).to(dev)
    baseline_trainable = count_trainable_parameters(model)

    train_loader, val_loader, _test_loader = make_loaders(
        cache, batch_size=cfg.batch_size, device=dev
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    started = datetime.now(timezone.utc).isoformat()
    config_payload: dict[str, Any] = {
        "model_type": f"artificial_{model_type}",
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "run_id": spec.run_id,
        "output_dir": str(output_dir),
        "seq_len": cache.seq_len,
        "device": str(dev),
        "started_at": started,
        "reference_run_dir": str(spec.reference_run_dir) if spec.reference_run_dir else None,
        "reference_trainable": int(reference_trainable),
        "baseline_trainable": int(baseline_trainable),
        "param_match_delta": int(baseline_trainable - reference_trainable),
        "param_ledger": param_ledger,
        "loader_contract": loader_contract_summary(
            cache, batch_size=cfg.batch_size, seed=spec.seed
        ),
    }
    if spec.train_augment is not None and spec.train_augment.is_active():
        config_payload["train_augment"] = spec.train_augment.to_dict()
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    sep = "=" * 72
    print(sep)
    print(f"  ARTIFICIAL RUN {spec.run_id}  ->  {output_dir}")
    print(
        f"  p={cache.pixels_per_step} T={cache.seq_len} D={cache.input_dim} "
        f"H={cfg.hidden_size} type={model_type} lr={spec.lr} epochs={spec.epochs} seed={spec.seed}"
    )
    print(
        f"  trainable: ref={reference_trainable:,} baseline={baseline_trainable:,} "
        f"delta={baseline_trainable - reference_trainable:+,}"
    )
    print(sep)

    val_loss0, val_acc0 = evaluate_loader(
        model, val_loader, criterion, dev, max_batches=spec.max_val_batches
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
            train_augment=spec.train_augment,
            pixels_per_step=cache.pixels_per_step,
        )
        val_loss, val_acc = evaluate_loader(
            model, val_loader, criterion, dev, max_batches=spec.max_val_batches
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

        # Strict accuracy improvement (no min_delta — avoids cutting
        # runs that gain critical hundredths in late epochs).
        if val_acc > best_val_acc:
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

        if (
            epoch >= spec.safety_val_collapse_after_epoch
            and val_acc < spec.safety_val_collapse_acc
        ):
            stop_reason = "val_collapse"
            print(f"  >>> stop: {stop_reason} val_acc={val_acc:.4f} at epoch {epoch}")
            break

        if epoch >= spec.early_stop_min_epochs:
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

    early_stopped = stop_reason != "completed"
    finished = datetime.now(timezone.utc).isoformat()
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
        hidden_size=cfg.hidden_size,
        best_val_acc=best_val_acc,
        best_epoch=best_epoch,
        final_train_acc=final_train_acc,
        final_val_acc=final_val_acc,
        reference_trainable=int(reference_trainable),
        baseline_trainable=int(baseline_trainable),
        stop_reason=stop_reason,
        epochs_completed=last_epoch,
        early_stopped=early_stopped,
    )

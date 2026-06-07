"""Evaluate artificial baseline runs (no nn_model_biological imports)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from nn_model_artificial.config import ArtificialModelConfig
from nn_model_artificial.data import PMNISTCache, batch_to_device, load_pmnist_cache, make_loaders
from nn_model_artificial.device import resolve_device
from nn_model_artificial.experiment import evaluate_loader
from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
from nn_model.run_layout import resolve_eval_cache_path

DEFAULT_EVAL_BATCH_SIZE = 128
MAX_EVAL_BATCH_SIZE = 256


def clamp_eval_batch_size(batch_size: int) -> int:
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {bs}")
    if bs > MAX_EVAL_BATCH_SIZE:
        return MAX_EVAL_BATCH_SIZE
    return bs


def load_run_config(run_dir: Path) -> tuple[ArtificialModelConfig, dict[str, Any]]:
    run_dir = Path(run_dir).expanduser().resolve()
    raw = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = ArtificialModelConfig(
        input_dim=int(raw.get("input_dim", 16)),
        hidden_size=int(raw.get("hidden_size", 364)),
        num_classes=int(raw.get("num_classes", 10)),
        cache_path=Path(raw["cache_path"]).resolve() if raw.get("cache_path") else None,
        lr=float(raw.get("lr", 1e-3)),
        weight_decay=float(raw.get("weight_decay", 0.01)),
        grad_clip_max=float(raw.get("grad_clip_max", 0.0)),
        batch_size=int(raw.get("batch_size", 64)),
        epochs=int(raw.get("epochs", 50)),
        num_workers=int(raw.get("num_workers", 0)),
    )
    return cfg, raw


def _load_checkpoint(path: Path, *, weights_only: bool = True) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=weights_only)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load {path} with weights_only={weights_only}. "
            "Use --unsafe-load for legacy checkpoints."
        ) from e
    if not isinstance(ckpt, dict):
        raise TypeError(f"checkpoint must be state_dict, got {type(ckpt)}")
    return ckpt


def _build_model_from_meta(cfg: ArtificialModelConfig, meta: dict[str, Any]) -> nn.Module:
    mt = str(meta.get("model_type", "artificial_gru"))
    if "rnn" in mt:
        return BaselineRNNModel(cfg.input_dim, cfg.hidden_size, cfg.num_classes)
    return BaselineGRUModel(cfg.input_dim, cfg.hidden_size, cfg.num_classes)


def load_model_from_run(
    run_dir: Path,
    *,
    checkpoint: Path | None = None,
    device: str | None = None,
    weights_only: bool = True,
) -> tuple[nn.Module, ArtificialModelConfig, torch.device, PMNISTCache, dict[str, Any]]:
    run_dir = Path(run_dir).expanduser().resolve()
    cfg, meta = load_run_config(run_dir)
    dev = resolve_device(device)
    ckpt_path = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint is not None
        else run_dir / "best_model.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")

    run_id = str(meta.get("run_id", run_dir.name))
    p_step = int(meta.get("pixels_per_step", cfg.input_dim))
    cache_path = resolve_eval_cache_path(run_id, p_step, cfg.cache_path)
    cfg = replace(cfg, cache_path=cache_path)
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    model = _build_model_from_meta(cfg, meta)
    model.load_state_dict(_load_checkpoint(ckpt_path, weights_only=weights_only))
    model.to(dev)
    model.eval()
    return model, cfg, dev, cache, meta


@torch.no_grad()
def evaluate_test_split(
    model: nn.Module,
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
) -> dict[str, float]:
    return evaluate_sequences(
        model.forward,
        cache,
        device=device,
        batch_size=batch_size,
        max_batches=max_batches,
        split="test",
    )


@torch.no_grad()
def evaluate_sequences(
    forward: Callable[[torch.Tensor], torch.Tensor],
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
    split: str = "test",
) -> dict[str, float]:
    bs = clamp_eval_batch_size(batch_size)
    train_loader, val_loader, test_loader = make_loaders(
        cache, batch_size=bs, device=device
    )
    if split == "test":
        loader = test_loader
    elif split == "val":
        loader = val_loader
    elif split == "train":
        loader = train_loader
    else:
        raise ValueError(f"split must be train|val|test, got {split!r}")

    class _Wrapper(nn.Module):
        def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
            super().__init__()
            self._fn = fn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._fn(x)

    wrapper = _Wrapper(forward).to(device)
    out = evaluate_loader(
        wrapper,
        loader,
        nn.CrossEntropyLoss(),
        device,
        max_batches=max_batches,
    )
    loss, acc = out
    n = len(loader.dataset)
    key_loss = f"{split}_loss" if split != "test" else "test_loss"
    key_acc = f"{split}_acc" if split != "test" else "test_acc"
    return {key_loss: float(loss), key_acc: float(acc), "n": int(n), "split": split}


@torch.no_grad()
def collect_predictions(
    forward: Callable[[torch.Tensor], torch.Tensor],
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
    split: str = "test",
) -> tuple[torch.Tensor, torch.Tensor]:
    bs = clamp_eval_batch_size(batch_size)
    train_loader, val_loader, test_loader = make_loaders(
        cache, batch_size=bs, device=device
    )
    loader = {"test": test_loader, "val": val_loader, "train": train_loader}[split]

    all_y: list[torch.Tensor] = []
    all_pred: list[torch.Tensor] = []
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        logits = forward(u)
        all_y.append(y.cpu())
        all_pred.append(logits.argmax(dim=1).cpu())
    return torch.cat(all_y, dim=0), torch.cat(all_pred, dim=0)


def plot_confusion_matrix(
    y_true: torch.Tensor | np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
    *,
    num_classes: int = 10,
    title: str = "Confusion matrix (test)",
) -> plt.Figure:
    from sklearn.metrics import confusion_matrix

    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    cm = confusion_matrix(yt, yp, labels=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    return fig

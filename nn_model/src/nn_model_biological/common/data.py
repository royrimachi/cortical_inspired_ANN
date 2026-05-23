"""Load pre-serialized p-MNIST cache from cortical_v2_prep.

Contract: ``PMNISTCache`` tensors always live on CPU. The training device receives
batches via ``batch_to_device`` (optionally after ``DataLoader`` ``pin_memory``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from nn_model_biological.common.device import batch_to_device

__all__ = [
    "PMNISTCache",
    "load_pmnist_cache",
    "make_loaders",
    "batch_to_device",
]


@dataclass
class PMNISTCache:
    train_u: torch.Tensor
    train_y: torch.Tensor
    val_u: torch.Tensor
    val_y: torch.Tensor
    test_u: torch.Tensor
    test_y: torch.Tensor
    pixels_per_step: int
    input_dim: int
    seq_len: int


def _ensure_cpu_tensors(*tensors: torch.Tensor) -> None:
    for t in tensors:
        if t.device.type != "cpu":
            raise ValueError(
                f"PMNISTCache must use CPU tensors, got {t.device}. "
                "Load with map_location='cpu' only."
            )


def load_pmnist_cache(
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> PMNISTCache:
    """Load cache; tensors are always placed on CPU."""
    loc = torch.device(map_location) if not isinstance(map_location, str) else map_location
    if str(loc) != "cpu" and getattr(loc, "type", str(loc)) != "cpu":
        warnings.warn(
            f"load_pmnist_cache: map_location={map_location!r} ignored; cache stays on CPU",
            stacklevel=2,
        )
    path = path.expanduser().resolve()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    train_u = obj["train_u"]
    p = int(obj["pixels_per_step"])
    _, t, d = train_u.shape
    cache = PMNISTCache(
        train_u=train_u,
        train_y=obj["train_y"].long(),
        val_u=obj["val_u"],
        val_y=obj["val_y"].long(),
        test_u=obj["test_u"],
        test_y=obj["test_y"].long(),
        pixels_per_step=p,
        input_dim=int(d),
        seq_len=int(t),
    )
    _ensure_cpu_tensors(
        cache.train_u,
        cache.train_y,
        cache.val_u,
        cache.val_y,
        cache.test_u,
        cache.test_y,
    )
    return cache


def make_loaders(
    cache: PMNISTCache,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    device: torch.device | None = None,
    seed: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build loaders from a CPU cache. ``device`` only sets ``pin_memory`` for CUDA."""
    _ensure_cpu_tensors(
        cache.train_u,
        cache.train_y,
        cache.val_u,
        cache.val_y,
        cache.test_u,
        cache.test_y,
    )
    pin = device is not None and device.type == "cuda"
    kw = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=pin,
    )
    train_kw = dict(kw)
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(int(seed))
        train_kw["generator"] = g
    train_loader = DataLoader(
        TensorDataset(cache.train_u, cache.train_y),
        shuffle=True,
        **train_kw,
    )
    val_loader = DataLoader(
        TensorDataset(cache.val_u, cache.val_y),
        shuffle=False,
        **kw,
    )
    test_loader = DataLoader(
        TensorDataset(cache.test_u, cache.test_y),
        shuffle=False,
        **kw,
    )
    return train_loader, val_loader, test_loader

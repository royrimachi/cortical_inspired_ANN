"""p-MNIST cache I/O — contract aligned with nn_model_biological.common.data (no v2 imports).

Train/val/test partitions come from the shared cache file (fixed at prep time).
Batch order parity with a V2 run requires the same ``seed`` passed to ``seed_all``
before ``make_loaders``, identical ``batch_size`` / ``num_workers``, and the same
cache path — train ``DataLoader`` uses ``shuffle=True`` without a fixed per-epoch
generator, matching V2 ``experiment.run_experiment``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from nn_model_artificial.device import batch_to_device

__all__ = [
    "PMNISTCache",
    "load_pmnist_cache",
    "make_loaders",
    "batch_to_device",
    "loader_contract_summary",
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
    path = Path(path).expanduser().resolve()
    loc = str(map_location)
    if loc != "cpu":
        warnings.warn(
            f"load_pmnist_cache: map_location={map_location!r} ignored; cache stays on CPU",
            stacklevel=2,
        )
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
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build loaders from CPU cache (same kwargs contract as v2.data.make_loaders)."""
    _ensure_cpu_tensors(
        cache.train_u,
        cache.train_y,
        cache.val_u,
        cache.val_y,
        cache.test_u,
        cache.test_y,
    )
    pin = device is not None and device.type == "cuda"
    kw: dict = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=pin,
    )
    train_loader = DataLoader(
        TensorDataset(cache.train_u, cache.train_y),
        shuffle=True,
        **kw,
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


def loader_contract_summary(
    cache: PMNISTCache,
    *,
    batch_size: int,
    seed: int,
) -> dict[str, object]:
    """Document loader settings for config.json / thesis reproducibility."""
    return {
        "cache_path": "shared_pmnist_cache",
        "train_shuffle": True,
        "val_shuffle": False,
        "test_shuffle": False,
        "batch_size": int(batch_size),
        "global_seed_before_loaders": int(seed),
        "train_partitions": {
            "train_n": int(cache.train_u.shape[0]),
            "val_n": int(cache.val_u.shape[0]),
            "test_n": int(cache.test_u.shape[0]),
        },
        "note": (
            "Call seed_all(seed) once before make_loaders to match V2 batch order "
            "protocol; per-epoch shuffle uses PyTorch global RNG advancement."
        ),
    }

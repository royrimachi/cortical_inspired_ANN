"""CPU cache + CUDA pin_memory loader must not raise."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.device import batch_to_device


@pytest.fixture
def cache_p16(prod_artifacts_dir: Path | None):
    if prod_artifacts_dir is None:
        pytest.skip("cortical_v2_prep artifacts not found")
    path = prod_artifacts_dir / "pmnist_cache_p16.pt"
    if not path.is_file():
        pytest.skip(f"missing {path}")
    return load_pmnist_cache(path)


def test_cache_stays_cpu(cache_p16) -> None:
    for name in ("train_u", "train_y", "val_u", "val_y", "test_u", "test_y"):
        t = getattr(cache_p16, name)
        assert t.device.type == "cpu", f"{name} on {t.device}"


def test_load_pmnist_cache_ignores_cuda_map_location(
    cache_p16, prod_artifacts_dir: Path | None
) -> None:
    if prod_artifacts_dir is None:
        pytest.skip("cortical_v2_prep artifacts not found")
    path = prod_artifacts_dir / "pmnist_cache_p16.pt"
    cache = load_pmnist_cache(path, map_location="cuda")
    assert cache.train_u.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_make_loaders_pin_memory_one_batch(cache_p16) -> None:
    dev = torch.device("cuda")
    train_loader, _, _ = make_loaders(cache_p16, batch_size=4, device=dev)
    u, y = next(iter(train_loader))
    assert u.device.type == "cpu"
    u, y = batch_to_device(u, y, dev)
    assert u.device.type == "cuda"
    assert y.device.type == "cuda"

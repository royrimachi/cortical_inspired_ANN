"""p-MNIST cache tensor shapes (when artifacts present)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch


@pytest.fixture
def artifacts_dir(prod_artifacts_dir: Path | None) -> Path | None:
    return prod_artifacts_dir


@pytest.mark.parametrize("p,T,d", [(4, 196, 4), (16, 49, 16), (28, 28, 28)])
def test_cache_shape_if_present(artifacts_dir: Path | None, p: int, T: int, d: int) -> None:
    if artifacts_dir is None:
        pytest.skip("artifacts not available")
    path = artifacts_dir / f"pmnist_cache_p{p}.pt"
    if not path.is_file():
        pytest.skip(f"{path.name} not built")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert int(obj["pixels_per_step"]) == p
    train_u = obj["train_u"]
    assert train_u.shape[1:] == (T, d)

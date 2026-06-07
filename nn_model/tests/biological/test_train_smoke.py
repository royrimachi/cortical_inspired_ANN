"""One-batch train smoke on cache subset."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from nn_model_biological.config import BioModelConfig
from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.task_model import PMNISTBioModel


def _pick_cache(artifacts_dir: Path) -> Path | None:
    for p in (16, 4, 28):
        path = artifacts_dir / f"pmnist_cache_p{p}.pt"
        if path.is_file():
            return path
    return None


@pytest.fixture
def cache_path(prod_artifacts_dir: Path | None) -> Path | None:
    if prod_artifacts_dir is None:
        return None
    return _pick_cache(prod_artifacts_dir)


def test_train_one_batch(cache_path: Path | None) -> None:
    if cache_path is None:
        pytest.skip("prod cache not available")
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cfg = BioModelConfig(
        input_dim=cache.input_dim,
        pixels_per_step=cache.pixels_per_step,
        cache_path=cache_path,
    )
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    train_loader, _, _ = make_loaders(cache, batch_size=8, device=torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    u, y = next(iter(train_loader))
    if cache.seq_len > 16:
        u = u[:, :16, :]
    opt.zero_grad(set_to_none=True)
    logits = model(u)
    assert torch.isfinite(logits).all()
    loss = crit(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    model.thalamus.clamp_masked_weights()
    dead = model.thalamus.row_mask == 0
    assert torch.all(model.thalamus.W_in.data[dead, :] == 0)


def test_train_finite_loss_p16(prod_artifacts_dir: Path | None) -> None:
    if prod_artifacts_dir is None:
        pytest.skip("artifacts not available")
    cache_path = prod_artifacts_dir / "pmnist_cache_p16.pt"
    if not cache_path.is_file():
        pytest.skip("pmnist_cache_p16.pt not built")
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cfg = BioModelConfig(
        input_dim=cache.input_dim,
        pixels_per_step=16,
        cache_path=cache_path,
    )
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    train_loader, _, _ = make_loaders(cache, batch_size=8, device=torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    u, y = next(iter(train_loader))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(u), y)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        model.thalamus.clamp_masked_weights()

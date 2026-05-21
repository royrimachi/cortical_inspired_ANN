"""Smoke test artificial training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nn_model_artificial.config import RunSpec
from nn_model_artificial.experiment import run_experiment


@pytest.fixture
def tiny_cache(tmp_path: Path) -> Path:
    n, t, d = 32, 4, 4
    path = tmp_path / "pmnist_cache_p4.pt"
    torch.save(
        {
            "pixels_per_step": 4,
            "perm": torch.arange(16),
            "train_u": torch.rand(n, t, d),
            "train_y": torch.randint(0, 10, (n,)),
            "val_u": torch.rand(8, t, d),
            "val_y": torch.randint(0, 10, (8,)),
            "test_u": torch.rand(8, t, d),
            "test_y": torch.randint(0, 10, (8,)),
        },
        path,
    )
    return path


def test_run_experiment_smoke(tiny_cache: Path) -> None:
    spec = RunSpec(
        run_id="smoke",
        pixels_per_step=4,
        epochs=1,
        batch_size=8,
        seed=42,
        max_train_batches=2,
        max_val_batches=1,
        output_dir=tiny_cache.parent / "run",
    )
    result = run_experiment(
        spec,
        cache_path=tiny_cache,
        hidden_size=24,
        reference_trainable=10_000,
        device="cpu",
    )
    assert (result.output_dir / "metrics.csv").is_file()
    assert result.best_epoch >= 0
    cfg = (result.output_dir / "config.json").read_text()
    assert "loader_contract" in cfg
    assert "global_seed_before_loaders" in cfg

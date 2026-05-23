"""Experiment runner artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from nn_model_biological.common.experiment import RunSpec, run_experiment


@pytest.fixture
def tiny_cache(tmp_path: Path, m2_toy_topo) -> Path:
    """Minimal cache file for experiment smoke."""
    n, t, d = 32, 4, 4
    u = torch.rand(n, t, d)
    y = torch.randint(0, 10, (n,))
    nv = 8
    path = tmp_path / "pmnist_cache_p4.pt"
    torch.save(
        {
            "pixels_per_step": 4,
            "train_u": u,
            "train_y": y,
            "val_u": u[:nv],
            "val_y": y[:nv],
            "test_u": u[:nv],
            "test_y": y[:nv],
            "perm": torch.arange(784),
        },
        path,
    )
    return path


def test_experiment_writes_metrics_and_epoch0_empty_train(
    tmp_path: Path,
    m2_toy_topo,
    tiny_cache: Path,
) -> None:
    art = tmp_path / "artifacts"
    art.mkdir()
    # Copy topology not needed if we point cell to existing — use m2 toy via mock:
    # run_experiment needs topology.pt — skip if we can't build quickly
    topo_files = (
        Path(__file__).resolve().parents[3] / "cortical_v2_prep" / "artifacts"
    )
    if not (topo_files / "topology.pt").is_file():
        pytest.skip("prod topology required for from_artifacts")
    import shutil

    for name in ("topology.pt", "w_bio_blocks.pt", "manifest.json"):
        shutil.copy(topo_files / name, art / name)
    shutil.copy(tiny_cache, art / "pmnist_cache_p4.pt")

    spec = RunSpec(
        run_id="test",
        pixels_per_step=4,
        epochs=1,
        batch_size=8,
        max_train_batches=2,
        max_val_batches=1,
        output_dir=tmp_path / "run",
        log_every_batches=0,
    )
    result = run_experiment(
        spec,
        artifacts_dir=art,
        device="cpu",
    )
    assert (result.output_dir / "config.json").is_file()
    assert (result.output_dir / "metrics.csv").is_file()
    df = pd.read_csv(
        result.output_dir / "metrics.csv",
        na_values=["", "nan"],
    )
    assert len(df) >= 2
    row0 = df[df["epoch"] == 0].iloc[0]
    assert pd.isna(row0["train_loss"])
    assert pd.isna(row0["train_acc"])
    assert not pd.isna(row0["val_loss"])
    row1 = df[df["epoch"] == 1].iloc[0]
    assert not pd.isna(row1["train_loss"])

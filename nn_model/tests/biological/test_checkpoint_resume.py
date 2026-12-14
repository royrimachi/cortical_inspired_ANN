"""Checkpoint pruning, resume parity, metrics append, and DataLoader seeding."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from nn_model_biological.common.checkpoint import (
    ResumeParityError,
    extract_model_state_dict,
    load_weights_and_optimizer,
    parse_metrics_last_epoch,
    save_periodic_checkpoint,
    validate_resume_parity,
)
from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.experiment import RunSpec, _append_metrics_row, run_experiment


def test_checkpoint_prune_keeps_single_file(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    every = 50
    for epoch in (50, 100, 150):
        bundle = {
            "format_version": 1,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "best_val_acc": 0.5,
            "best_epoch": epoch,
        }
        save_periodic_checkpoint(
            tmp_path,
            epoch=epoch,
            checkpoint_every=every,
            bundle=bundle,
        )
    ckpt_dir = tmp_path / "checkpoints"
    files = list(ckpt_dir.glob("epoch_*.pt"))
    assert len(files) == 1
    assert files[0].name == "epoch_0150.pt"
    assert not (ckpt_dir / "epoch_0100.pt").exists()
    assert not (ckpt_dir / "epoch_0050.pt").exists()


def test_parse_metrics_last_epoch(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    _append_metrics_row(
        path, epoch=0, train_loss=None, train_acc=None, val_loss=1.0, val_acc=0.1, write_header=True
    )
    _append_metrics_row(path, epoch=1, train_loss=0.5, train_acc=0.2, val_loss=0.4, val_acc=0.3)
    _append_metrics_row(path, epoch=2, train_loss=0.4, train_acc=0.3, val_loss=0.3, val_acc=0.4)
    assert parse_metrics_last_epoch(path) == 2


def test_resume_parity_rejects_mismatch() -> None:
    source = {
        "cache_path": "/a/pmnist_cache_p16.pt",
        "pixels_per_step": 16,
        "cell_type": "gru_bio",
        "readout_pool": "last",
        "readout_tail_steps": 5,
        "lambda_r": 1.0,
        "lambda_z": 1.0,
        "lambda_h": 1.0,
        "lambda_rec": 1.0,
        "tau_source": "builtin",
        "tau_config": None,
        "batch_size": 64,
        "seed": 0,
        "lr": 0.003,
        "weight_decay": 0.01,
        "grad_clip_max": 0.0,
    }
    requested = dict(source)
    requested["cell_type"] = "rnn_bio"
    with pytest.raises(ResumeParityError, match="cell_type"):
        validate_resume_parity(source, requested, mode="continue")


def test_legacy_best_model_cold_start_warns(tmp_path: Path) -> None:
    model = nn.Linear(3, 2)
    path = tmp_path / "best_model.pt"
    torch.save(model.state_dict(), path)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model2 = nn.Linear(3, 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, _, _, cold = load_weights_and_optimizer(model2, opt, path)
    assert cold is True
    assert any("cold-start" in str(x.message).lower() for x in w)


def test_extract_model_state_dict_roundtrip(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    plain = model.state_dict()
    torch.save(plain, tmp_path / "plain.pt")
    loaded = extract_model_state_dict(torch.load(tmp_path / "plain.pt", weights_only=True))
    assert set(loaded.keys()) == set(plain.keys())

    bundle = {
        "format_version": 1,
        "epoch": 3,
        "model": plain,
        "optimizer": {},
    }
    torch.save(bundle, tmp_path / "full.pt")
    loaded2 = extract_model_state_dict(torch.load(tmp_path / "full.pt", weights_only=False))
    assert set(loaded2.keys()) == set(plain.keys())


def test_dataloader_seed_reproducible(tmp_path: Path) -> None:
    n, t, d = 64, 4, 4
    path = tmp_path / "pmnist_cache_p4.pt"
    torch.save(
        {
            "pixels_per_step": 4,
            "train_u": torch.rand(n, t, d),
            "train_y": torch.randint(0, 10, (n,)),
            "val_u": torch.rand(8, t, d),
            "val_y": torch.randint(0, 10, (8,)),
            "test_u": torch.rand(8, t, d),
            "test_y": torch.randint(0, 10, (8,)),
            "perm": torch.arange(784),
        },
        path,
    )
    cache = load_pmnist_cache(path)

    def first_batch_sums(seed: int) -> tuple[float, float]:
        loader, _, _ = make_loaders(cache, batch_size=8, seed=seed)
        u, y = next(iter(loader))
        return float(u.sum()), float(y.sum())

    assert first_batch_sums(42) == first_batch_sums(42)
    assert first_batch_sums(42) != first_batch_sums(43)


@pytest.fixture
def tiny_art_dir(tmp_path: Path, m2_toy_topo) -> Path | None:
    topo_files = Path(__file__).resolve().parents[3] / "cortical_v2_prep" / "artifacts"
    if not (topo_files / "topology.pt").is_file():
        return None
    import shutil

    art = tmp_path / "artifacts"
    art.mkdir()
    for name in ("topology.pt", "w_bio_blocks.pt", "manifest.json"):
        shutil.copy(topo_files / name, art / name)
    n, t, d = 32, 4, 4
    torch.save(
        {
            "pixels_per_step": 4,
            "train_u": torch.rand(n, t, d),
            "train_y": torch.randint(0, 10, (n,)),
            "val_u": torch.rand(8, t, d),
            "val_y": torch.randint(0, 10, (8,)),
            "test_u": torch.rand(8, t, d),
            "test_y": torch.randint(0, 10, (8,)),
            "perm": torch.arange(784),
        },
        art / "pmnist_cache_p4.pt",
    )
    return art


def test_resume_continue_appends_metrics(tiny_art_dir: Path | None) -> None:
    if tiny_art_dir is None:
        pytest.skip("prod topology required")
    run_dir = tiny_art_dir.parent / "run_cont"
    spec1 = RunSpec(
        run_id="r1",
        pixels_per_step=4,
        epochs=2,
        batch_size=8,
        max_train_batches=2,
        max_val_batches=1,
        output_dir=run_dir,
        log_every_batches=0,
        checkpoint_every=0,
        seed=7,
    )
    run_experiment(spec1, artifacts_dir=tiny_art_dir, device="cpu")
    assert parse_metrics_last_epoch(run_dir / "metrics.csv") == 2

    spec2 = RunSpec(
        run_id="r1",
        pixels_per_step=4,
        epochs=4,
        batch_size=8,
        max_train_batches=2,
        max_val_batches=1,
        output_dir=run_dir,
        log_every_batches=0,
        checkpoint_every=0,
        seed=7,
    )
    run_experiment(
        spec2,
        artifacts_dir=tiny_art_dir,
        device="cpu",
        resume_run_dir=run_dir,
    )
    assert parse_metrics_last_epoch(run_dir / "metrics.csv") == 4
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("seed") == 7
    assert "resumed_at" in cfg

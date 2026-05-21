"""Whisker-frequency challenge: stimulus, shuffle baseline, training gates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nn_model.blueprint import load_blueprint_matrices, permute_presynaptic_bundle
from nn_model.challenges.registry import get
from nn_model.challenges.whisker_frequency import train_loop as _wf_train_loop  # noqa: F401
from nn_model.challenges.whisker_frequency.dataset import build_fixed_val_set
from nn_model.challenges.whisker_frequency.model import BioTaskModel
from nn_model.challenges.whisker_frequency.sanity import overfit_single_batch, stimulus_only_accuracy
from nn_model.challenges.whisker_frequency.stimulus import (
    StimulusConfig,
    StimulusGenerator,
    psychometric_pair_rates,
)
from nn_model.challenges.whisker_frequency.trainer import evaluate_on_fixed_set
from nn_model.challenges.whisker_frequency.train_loop import WhiskerTrainConfig, build_bio_task_model, train_whisker_frequency
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"


def test_psychometric_pair_rates_symmetric() -> None:
    lo, hi = psychometric_pair_rates(30.0, 20.0)
    assert lo == pytest.approx(20.0)
    assert hi == pytest.approx(40.0)
    lo0, hi0 = psychometric_pair_rates(10.0, 30.0)
    assert lo0 == pytest.approx(0.0)


def test_permute_presynaptic_preserves_matrix_shapes_and_row_mass() -> None:
    m = load_blueprint_matrices(FIXTURE)
    p = permute_presynaptic_bundle(m, seed=7)
    B = int(m["num_bins"])
    assert p["p_density"].shape == (B, B)
    assert len(p["src_labels"]) == B
    assert p["tgt_labels"] == m["tgt_labels"]
    for key in ("p_density", "n_synapses"):
        a0 = np.asarray(m[key], dtype=np.float64)
        a1 = np.asarray(p[key], dtype=np.float64)
        assert np.allclose(np.sort(a0.sum(axis=1)), np.sort(a1.sum(axis=1)))


def test_stimulus_generator_shape_and_class_mean() -> None:
    cfg = StimulusConfig(hz_class0=10.0, hz_class1=50.0, dt_ms=1.0, steps=5000, amplitude=1.0)
    gen = StimulusGenerator(cfg)
    labels = torch.zeros(32, dtype=torch.long)
    u = gen.sample_batch(labels, base_seed=1, device=torch.device("cpu"), dtype=torch.float32)
    assert u.shape == (32, 5000, 1)
    p = 10.0 * 1e-3
    mean_spikes = float(u.mean())
    assert abs(mean_spikes - p) < 0.02


def test_stimulus_baseline_discriminates() -> None:
    gen = StimulusGenerator(StimulusConfig(hz_class0=20.0, hz_class1=40.0, steps=500))
    acc = stimulus_only_accuracy(
        gen, n_trials=800, seed=1, device=torch.device("cpu"), dtype=torch.float32
    )
    assert acc > 0.85


def test_registry_whisker_frequency() -> None:
    fn = get("whisker_frequency")
    assert callable(fn)


def test_readout_pool_mean_full() -> None:
    torch.manual_seed(0)
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        FIXTURE,
        tau=0.01,
        n_per_bin=2,
        n_per_bin_mode="uniform",
        seed=0,
        global_gain=0.2,
        leak_enabled=False,
        secondary_input_bin=8,
    )
    model = BioTaskModel(rnn, readout_pool="mean_full")
    u = torch.randn(2, 20, 1)
    logits = model(u)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_val_set_deterministic() -> None:
    gen = StimulusGenerator(StimulusConfig(steps=16))
    v1 = build_fixed_val_set(gen, n_trials=20, seed=99, device=torch.device("cpu"), dtype=torch.float32)
    v2 = build_fixed_val_set(gen, n_trials=20, seed=99, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(v1.u, v2.u)
    assert torch.equal(v1.labels, v2.labels)


def test_overfit_single_batch_toy() -> None:
    cfg = WhiskerTrainConfig(
        csv_path=FIXTURE,
        output_dir=Path("/tmp/unused"),
        n_per_bin=2,
        n_per_bin_mode="uniform",
        leak_enabled=False,
        global_gain=1.0,
        hz_low=10.0,
        hz_high=50.0,
        steps=20,
        readout_pool="mean_full",
    )
    model = build_bio_task_model(cfg)
    gen = StimulusGenerator(StimulusConfig(hz_class0=cfg.hz_low, hz_class1=cfg.hz_high, steps=cfg.steps))
    from nn_model.challenges.whisker_frequency.sanity import make_fixed_batch

    u, labels = make_fixed_batch(gen, batch_size=4, seed=0, device=torch.device("cpu"), dtype=torch.float32)
    ok, acc, _ = overfit_single_batch(
        model,
        gen,
        u=u,
        labels=labels,
        max_steps=800,
        lr=0.2,
        grad_clip=0.0,
        readout_only=False,
        h0_std=0.01,
        device=torch.device("cpu"),
        dtype=torch.float32,
        target_acc=0.95,
    )
    assert ok, f"overfit failed acc={acc}"


def test_train_whisker_frequency_tiny_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "whisker_smoke"
    cfg = WhiskerTrainConfig(
        csv_path=FIXTURE,
        output_dir=out_dir,
        batch_size=4,
        batches_per_epoch=2,
        val_trials=16,
        stage1_epochs=1,
        stage2_epochs=1,
        early_stop_patience=0,
        steps=16,
        max_total_neurons=500,
        n_per_bin=2,
    )
    out = train_whisker_frequency(cfg)
    assert (out_dir / "whisker_freq_train.csv").is_file()
    assert (out_dir / "whisker_freq_model.pt").is_file()
    assert (out_dir / "run_config.json").is_file()
    assert "model" in out
    val_set = build_fixed_val_set(
        StimulusGenerator(StimulusConfig(steps=cfg.steps)),
        n_trials=8,
        seed=cfg.seed + 50_000,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    acc = evaluate_on_fixed_set(out["model"], val_set, h0_std=cfg.h0_std)
    assert 0.0 <= acc <= 1.0

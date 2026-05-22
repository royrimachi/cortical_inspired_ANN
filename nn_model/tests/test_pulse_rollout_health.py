"""Rollout health dict and finite dynamics on toy blueprint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nn_model.pulse_rollout import rollout_mean_abs, rollout_with_pre_stats
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint

TOY = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"


def test_rollout_mean_abs_health_finite_toy() -> None:
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        seed=7,
        global_gain=0.5,
        fan_in_normalize=True,
        init_legacy=True,
    )
    series, max_abs_h, health = rollout_mean_abs(
        rnn,
        steps=8,
        pulse_step=2,
        pulse_width=1,
        pulse_amplitude=0.5,
        h0_std=0.01,
        seed=7,
    )
    assert health["all_finite"] is True
    assert health["first_bad_step"] is None
    assert np.isfinite(series).all()
    assert series.shape == (8, int(rnn.linear.num_bins))


def test_rollout_with_pre_stats_matches_mean_abs_health_keys() -> None:
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        seed=11,
        global_gain=0.3,
        fan_in_normalize=True,
        init_legacy=True,
    )
    a = rollout_mean_abs(
        rnn,
        steps=5,
        pulse_step=1,
        pulse_width=1,
        pulse_amplitude=0.2,
        h0_std=0.02,
        seed=99,
    )
    b = rollout_with_pre_stats(
        rnn,
        steps=5,
        pulse_step=1,
        pulse_width=1,
        pulse_amplitude=0.2,
        h0_std=0.02,
        seed=99,
    )
    assert a[2].keys() == b[4].keys()
    assert a[2]["all_finite"] == b[4]["all_finite"]
    assert np.allclose(a[0], b[0])

"""Phase 2.1: full blueprint tensors, biological widths, spatial init."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nn_model.blueprint import biological_n_per_bin, load_blueprint_matrices, n_src_per_bin
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint

TOY = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"


def test_toy_blueprint_loads_extended_matrices() -> None:
    m = load_blueprint_matrices(TOY)
    B = int(m["num_bins"])
    assert m["sigma_dist"].shape == (B, B)
    assert m["n_src"].shape == (B, B)
    assert m["n_tgt"].shape == (B, B)
    assert np.isfinite(m["n_src"][4, 4]).all()
    assert int(m["n_src"][4, 8]) == 100


def test_n_src_per_bin_toy() -> None:
    m = load_blueprint_matrices(TOY)
    v = n_src_per_bin(m)
    assert v.shape == (int(m["num_bins"]),)
    assert int(v[4]) == 100
    assert int(v[8]) == 90


def test_biological_n_per_bin_respects_max_total() -> None:
    m = load_blueprint_matrices(TOY)
    n = biological_n_per_bin(m, lambda_scale=1.0, n_min=2, max_total_neurons=40)
    assert int(n.sum()) <= 40
    assert (n >= 2).all()


def test_full_init_differs_from_legacy_same_seed() -> None:
    torch.manual_seed(42)
    r_full = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        seed=42,
        fan_in_normalize=True,
        init_legacy=False,
    )
    torch.manual_seed(42)
    r_leg = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        seed=42,
        fan_in_normalize=True,
        init_legacy=True,
    )
    key = "s_04_t_08"
    assert not torch.allclose(
        F.softplus(r_full.linear.blocks[key]),
        F.softplus(r_leg.linear.blocks[key]),
    )
    torch.manual_seed(12345)
    r0 = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        spatial_lambda=None,
        global_gain=1.0,
        fan_in_normalize=True,
        seed=12345,
        init_legacy=True,
    )
    torch.manual_seed(12345)
    r1 = build_bio_block_sparse_rnn_from_blueprint(
        TOY,
        tau=0.01,
        n_per_bin=2,
        spatial_lambda=80.0,
        global_gain=1.0,
        fan_in_normalize=True,
        seed=12345,
        init_legacy=True,
    )
    key = "s_04_t_08"
    w0 = F.softplus(r0.linear.blocks[key])
    w1 = F.softplus(r1.linear.blocks[key])
    assert float(w1.mean()) < float(w0.mean())

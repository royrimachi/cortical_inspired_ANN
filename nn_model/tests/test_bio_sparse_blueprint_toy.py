"""Topology Dale-from-label and integration with toy blueprint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nn_model.blueprint import load_blueprint_matrices
from nn_model.topology import (
    block_mask_from_p_density,
    block_mask_topk_per_row,
    dale_sign_from_label,
    dale_sign_from_src_labels,
)


def test_dale_sign_from_label_suffix() -> None:
    assert dale_sign_from_label("L23_PC") == 1.0
    assert dale_sign_from_label("L4_PV") == -1.0
    assert dale_sign_from_label("L6_VIP") == -1.0


def test_block_mask_topk_with_tau() -> None:
    p = np.array([[0.5, 0.1, 0.2], [0.0, 0.9, 0.05], [0.3, 0.3, 0.3]], dtype=np.float64)
    m = block_mask_topk_per_row(p, k=1, also_apply_tau=0.15)
    assert m[0, 0] and not m[0, 1]
    assert m[1, 1]


def test_toy_blueprint_highway_l4_to_l5() -> None:
    fixture = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"
    bundle = load_blueprint_matrices(fixture)
    assert bundle["num_bins"] == 9
    sig = dale_sign_from_src_labels(bundle["src_labels"])
    assert sig[4] == 1.0
    mask = block_mask_from_p_density(bundle["p_density"], tau=0.01)
    assert mask[4, 8]
    torch.manual_seed(42)
    from nn_model.bio_sparse_layer import BioSparseRecurrentLinear
    from nn_model.initializers import initialize_block_parameters_conductance
    from nn_model.rnn import BioBlockSparseRNN

    mask_t = torch.from_numpy(mask)
    sigma_t = torch.from_numpy(sig.astype(np.float32))
    lin = BioSparseRecurrentLinear(
        9,
        2,
        mask_t,
        sigma_t,
        dtype=torch.float32,
        verbose=False,
        src_labels=bundle["src_labels"],
        tgt_labels=bundle["tgt_labels"],
        fan_in_normalize=False,
    )
    initialize_block_parameters_conductance(
        lin.blocks,
        mu_weight=bundle["mu_weight"],
        sigma_weight=bundle["sigma_weight"],
        mask=mask,
    )
    rnn = BioBlockSparseRNN(lin, input_bin=4, readout_bin=8, input_dim=1, global_gain=1.0)
    with torch.no_grad():
        rnn.B_in.fill_(2.0)
        rnn.bias.zero_()

    h0 = torch.zeros(1, lin.n_total)
    u = torch.ones(1, 1)
    h1 = rnn(h0, u)
    i4_0, i4_1 = lin.segment_slice(4)
    assert float(h1[:, i4_0:i4_1].norm()) > 0.01

    u0 = torch.zeros(1, 1)
    h2 = rnn(h1, u0)
    r0, r1 = lin.segment_slice(8)
    assert float(h2[:, r0:r1].norm()) > 1e-3


def test_build_factory_smoke() -> None:
    from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint

    fixture = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        fixture,
        tau=0.01,
        n_per_bin=2,
        seed=123,
        global_gain=1.0,
        fan_in_normalize=False,
    )
    h = torch.zeros(1, rnn.linear.n_total)
    h2 = rnn(rnn(h, torch.ones(1, 1)), torch.zeros(1, 1))
    assert h2.shape == (1, rnn.linear.n_total)

"""BioSparseRecurrentLinear unit tests (synthetic mask)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nn_model.bio_sparse_layer import BioSparseRecurrentLinear


def test_bio_sparse_forward_shape_and_dale() -> None:
    B = 3
    n = 2
    mask = torch.tensor(
        [[True, True, False], [False, True, False], [False, False, True]],
        dtype=torch.bool,
    )
    sigma = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32)
    lin = BioSparseRecurrentLinear(
        B,
        n,
        mask,
        sigma,
        dtype=torch.float32,
        verbose=False,
        src_labels=["X_PC", "Y_PV", "Z_VIP"],
        tgt_labels=["a", "b", "c"],
    )
    h = torch.randn(4, lin.n_total)
    z = lin(h)
    assert z.shape == h.shape
    # Inhibitory source row 1 only connects to t=1: W_eff should be <= 0 elementwise
    key = "s_01_t_01"
    w_eff = sigma[1] * F.softplus(lin.blocks[key])
    assert float(w_eff.max()) <= 0.0


def test_bio_sparse_masked_block_has_no_param() -> None:
    B = 2
    mask = torch.tensor([[True, False], [False, False]], dtype=torch.bool)
    sigma = torch.tensor([1.0, -1.0], dtype=torch.float32)
    lin = BioSparseRecurrentLinear(2, 1, mask, sigma, src_labels=["A_PC", "B_PV"], tgt_labels=["a", "b"])
    assert len(lin.blocks) == 1
    assert "s_00_t_00" in lin.blocks


def test_sparsity_parameter_count_vs_dense() -> None:
    B, n = 3, 2
    mask = torch.tensor(
        [[True, False, False], [False, True, False], [False, False, False]],
        dtype=torch.bool,
    )
    sigma = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32)
    lin = BioSparseRecurrentLinear(B, n, mask, sigma, src_labels=["a", "b", "c"], tgt_labels=["x", "y", "z"])
    n_sparse = sum(p.numel() for p in lin.parameters())
    n_dense = (B * n) ** 2
    assert n_sparse < n_dense


def test_forward_logs_when_verbose(caplog) -> None:
    import logging

    B = 2
    mask = torch.tensor([[True, False], [False, False]], dtype=torch.bool)
    sigma = torch.tensor([1.0, -1.0], dtype=torch.float32)
    with caplog.at_level(logging.INFO, logger="nn_model.bio_sparse"):
        lin = BioSparseRecurrentLinear(
            B,
            1,
            mask,
            sigma,
            verbose=True,
            src_labels=["A_PC", "B_PV"],
            tgt_labels=["t0", "t1"],
        )
        lin(torch.zeros(1, lin.n_total))
    msgs = [r.message for r in caplog.records]
    assert any("forward_block" in m for m in msgs)
    assert any("A_PC" in m for m in msgs)


def test_fan_in_scales_recurrent_output() -> None:
    """With same thetas, normalized forward equals unnormalized times 1/sqrt(fan_in_t)."""
    B, n = 2, 3
    mask = torch.tensor([[True, True], [False, False]], dtype=torch.bool)
    sigma = torch.tensor([1.0, -1.0], dtype=torch.float32)
    lin_on = BioSparseRecurrentLinear(
        B,
        n,
        mask,
        sigma,
        dtype=torch.float32,
        fan_in_normalize=True,
        src_labels=["s0", "s1"],
        tgt_labels=["t0", "t1"],
    )
    lin_off = BioSparseRecurrentLinear(
        B,
        n,
        mask,
        sigma,
        dtype=torch.float32,
        fan_in_normalize=False,
        src_labels=["s0", "s1"],
        tgt_labels=["t0", "t1"],
    )
    torch.manual_seed(0)
    for k in lin_on.blocks:
        lin_off.blocks[k].data.copy_(lin_on.blocks[k].data)
    h = torch.randn(1, lin_on.n_total)
    z_on = lin_on(h)
    z_off = lin_off(h)
    # fan_in for t=0 and t=1 is n (only source 0 connects)
    scale = 1.0 / float(n) ** 0.5
    assert torch.allclose(z_on, z_off * scale, rtol=1e-5, atol=1e-6)

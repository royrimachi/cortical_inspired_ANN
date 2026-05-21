"""Phase 3: leaky state update and inhibitory pathway gain."""
from __future__ import annotations

import numpy as np
import torch

from nn_model.bio_sparse_layer import BioSparseRecurrentLinear
from nn_model.rnn import BioBlockSparseRNN, build_leak_alpha_per_unit


def test_build_leak_alpha_disabled_is_all_ones() -> None:
    ns = torch.tensor([2, 3], dtype=torch.long)
    la = build_leak_alpha_per_unit(
        ns,
        ["L4_PC", "L4_PV"],
        device=torch.device("cpu"),
        dtype=torch.float32,
        leak_enabled=False,
        dt_ms=1.0,
    )
    assert la.shape == (5,)
    assert torch.allclose(la, torch.ones(5))


def test_build_leak_alpha_pc_pv_defaults() -> None:
    ns = torch.tensor([1, 1], dtype=torch.long)
    la = build_leak_alpha_per_unit(
        ns,
        ["L4_PC", "L4_PV"],
        device=torch.device("cpu"),
        dtype=torch.float32,
        leak_enabled=True,
        dt_ms=1.0,
        tau_pc_ms=20.0,
        tau_pv_ms=10.0,
        tau_sst_ms=15.0,
        tau_vip_ms=15.0,
    )
    assert abs(float(la[0].item()) - 0.05) < 1e-5  # 1/20
    assert abs(float(la[1].item()) - 0.1) < 1e-5  # 1/10


def test_leak_alpha_one_matches_legacy_tanh_forward() -> None:
    mask = torch.tensor([[True]], dtype=torch.bool)
    sigma = torch.tensor([1.0], dtype=torch.float32)
    lin = BioSparseRecurrentLinear(1, 1, mask, sigma, dtype=torch.float32, fan_in_normalize=False)
    with torch.no_grad():
        lin.blocks["s_00_t_00"].normal_(0.0, 0.3)
    rnn = BioBlockSparseRNN(lin, input_bin=0, readout_bin=0, input_dim=1, global_gain=0.7, leak_alpha=None)
    assert torch.allclose(rnn.leak_alpha, torch.ones(1))
    h = torch.randn(1, 1)
    u = torch.randn(1, 1)
    pre = rnn.pre_activation(h, u)
    y = rnn(h, u)
    assert torch.allclose(y, torch.tanh(pre))


def test_leaky_forward_decays_with_zero_recurrent_drive() -> None:
    mask = torch.tensor([[True]], dtype=torch.bool)
    sigma = torch.tensor([1.0], dtype=torch.float32)
    lin = BioSparseRecurrentLinear(1, 1, mask, sigma, dtype=torch.float32, fan_in_normalize=False)
    with torch.no_grad():
        lin.blocks["s_00_t_00"].fill_(-50.0)
    alpha = torch.tensor([0.25], dtype=torch.float32)
    rnn = BioBlockSparseRNN(lin, input_bin=0, readout_bin=0, input_dim=1, global_gain=1.0, leak_alpha=alpha)
    with torch.no_grad():
        rnn.bias.zero_()
        rnn.B_in.zero_()
    h = torch.ones(1, 1)
    u = torch.zeros(1, 1)
    for _ in range(30):
        h = rnn(h, u)
    assert float(h.abs().mean()) < 0.05


def test_inh_gain_scales_inhibitory_block_magnitude() -> None:
    """PV (σ=-1) → PC: larger inh_gain increases |z| for fixed positive h_pv."""
    mask = np.array([[False, False], [True, False]], dtype=bool)
    mask_t = torch.from_numpy(mask)
    sigma = torch.tensor([1.0, -1.0], dtype=torch.float32)
    lin1 = BioSparseRecurrentLinear(
        2,
        1,
        mask_t,
        sigma,
        dtype=torch.float32,
        fan_in_normalize=False,
        inh_gain=1.0,
        src_labels=["L4_PC", "L4_PV"],
        tgt_labels=["L4_PC", "L4_PV"],
    )
    lin2 = BioSparseRecurrentLinear(
        2,
        1,
        mask_t,
        sigma,
        dtype=torch.float32,
        fan_in_normalize=False,
        inh_gain=2.0,
        src_labels=["L4_PC", "L4_PV"],
        tgt_labels=["L4_PC", "L4_PV"],
    )
    with torch.no_grad():
        for lin in (lin1, lin2):
            lin.blocks["s_01_t_00"].fill_(0.5)
    h = torch.tensor([[0.0, 0.8]], dtype=torch.float32)
    z1 = lin1(h)
    z2 = lin2(h)
    z_pc_1 = float(z1[0, 0].item())
    z_pc_2 = float(z2[0, 0].item())
    assert z_pc_1 < 0 and z_pc_2 < 0
    assert abs(z_pc_2) > abs(z_pc_1) * 1.5

"""Thalamic W_in row masking and clamp hygiene."""

from __future__ import annotations

import torch

from nn_model_biological.common.bin_roles import (
    bin_index_for_label,
    row_mask_from_bins,
    thalamic_target_bin_indices,
    unit_slice,
)
from nn_model_biological.common.routing import ThalamicInputProjection


def test_row_mask_only_l4_l6_pc(m2_toy_topo) -> None:
    labels = m2_toy_topo.src_labels
    thal_bins = thalamic_target_bin_indices(labels)
    mask = row_mask_from_bins(
        torch.from_numpy(m2_toy_topo.offsets),
        thal_bins,
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    b_l23 = bin_index_for_label(labels, "L23_PC")
    b_pv = bin_index_for_label(labels, "L23_PV")
    s_l23, e_l23 = unit_slice(m2_toy_topo.offsets, b_l23)
    s_pv, e_pv = unit_slice(m2_toy_topo.offsets, b_pv)
    assert mask[s_l23:e_l23].sum() == 0
    assert mask[s_pv:e_pv].sum() == 0
    b_l4 = bin_index_for_label(labels, "L4_PC")
    b_l6 = bin_index_for_label(labels, "L6_PC")
    s_l4, e_l4 = unit_slice(m2_toy_topo.offsets, b_l4)
    s_l6, e_l6 = unit_slice(m2_toy_topo.offsets, b_l6)
    assert mask[s_l4:e_l4].sum() == e_l4 - s_l4
    assert mask[s_l6:e_l6].sum() == e_l6 - s_l6


def test_thalamus_drive_zero_off_target(m2_toy_topo) -> None:
    labels = m2_toy_topo.src_labels
    thal_bins = thalamic_target_bin_indices(labels)
    mask = row_mask_from_bins(
        torch.from_numpy(m2_toy_topo.offsets),
        thal_bins,
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    proj = ThalamicInputProjection(m2_toy_topo.H, 4, mask)
    x = torch.randn(3, 4)
    drive = proj(x)
    b_l23 = bin_index_for_label(labels, "L23_PC")
    s_l23, e_l23 = unit_slice(m2_toy_topo.offsets, b_l23)
    assert torch.allclose(drive[:, s_l23:e_l23], torch.zeros(3, e_l23 - s_l23))


def test_thalamus_grad_masked_rows_zero(m2_toy_topo) -> None:
    labels = m2_toy_topo.src_labels
    mask = row_mask_from_bins(
        torch.from_numpy(m2_toy_topo.offsets),
        thalamic_target_bin_indices(labels),
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    proj = ThalamicInputProjection(m2_toy_topo.H, 4, mask)
    x = torch.randn(2, 4, requires_grad=False)
    drive = proj(x).sum()
    drive.backward()
    dead = mask == 0
    assert proj.W_in.grad is not None
    assert torch.all(proj.W_in.grad[dead, :] == 0)


def test_clamp_after_optimizer_step(m2_toy_topo) -> None:
    labels = m2_toy_topo.src_labels
    mask = row_mask_from_bins(
        torch.from_numpy(m2_toy_topo.offsets),
        thalamic_target_bin_indices(labels),
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    proj = ThalamicInputProjection(m2_toy_topo.H, 4, mask)
    opt = torch.optim.Adam(proj.parameters(), lr=0.1)
    x = torch.randn(2, 4)
    proj(x).sum().backward()
    opt.step()
    proj.clamp_masked_weights()
    dead = mask == 0
    assert torch.all(proj.W_in.data[dead, :] == 0)


def test_thalamus_batched_time(m2_toy_topo) -> None:
    mask = row_mask_from_bins(
        torch.from_numpy(m2_toy_topo.offsets),
        thalamic_target_bin_indices(m2_toy_topo.src_labels),
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    proj = ThalamicInputProjection(m2_toy_topo.H, 4, mask)
    x = torch.randn(2, 5, 4)
    drive = proj(x)
    assert drive.shape == (2, 5, m2_toy_topo.H)

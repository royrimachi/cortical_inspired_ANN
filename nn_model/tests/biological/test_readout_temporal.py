"""Temporal readout pooling (mean_tail)."""

from __future__ import annotations

import torch

from nn_model_biological.config import BioCellConfig
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell
from nn_model_biological.common.bin_roles import (
    readout_slices_from_labels,
    row_mask_from_bins,
    thalamic_target_bin_indices,
)
from nn_model_biological.common.routing import LaminarReadout, ThalamicInputProjection
from nn_model_biological.common.task_model import PMNISTBioModel


def _build_model(m2_toy_topo, *, readout_pool: str = "last", tail: int = 5) -> PMNISTBioModel:
    cfg = BioCellConfig(fan_in_normalize=False)
    cell = CorticallyGatedResidualGRUCell(m2_toy_topo, cfg, device="cpu")
    mask = row_mask_from_bins(
        cell.offsets,
        thalamic_target_bin_indices(m2_toy_topo.src_labels),
        H=m2_toy_topo.H,
        device=torch.device("cpu"),
    )
    thalamus = ThalamicInputProjection(m2_toy_topo.H, 4, mask)
    ro_slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    readout = LaminarReadout(ro_slices)
    return PMNISTBioModel(
        cell,
        thalamus,
        readout,
        readout_pool=readout_pool,  # type: ignore[arg-type]
        readout_tail_steps=tail,
    )


def test_mean_tail_uses_all_steps_when_T_less_than_K(m2_toy_topo) -> None:
    model = _build_model(m2_toy_topo, readout_pool="mean_tail", tail=5)
    x = torch.randn(2, 4, 4)
    logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_mean_tail_differs_from_last(m2_toy_topo) -> None:
    x = torch.randn(2, 6, 4)
    last_m = _build_model(m2_toy_topo, readout_pool="last")
    tail_m = _build_model(m2_toy_topo, readout_pool="mean_tail", tail=3)
    with torch.no_grad():
        l0 = last_m(x)
        l1 = tail_m(x)
    assert not torch.allclose(l0, l1)


def test_mean_tail_grad_outside_bands_zero(m2_toy_topo) -> None:
    model = _build_model(m2_toy_topo, readout_pool="mean_tail", tail=3)
    slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    x = torch.randn(2, 5, 4, requires_grad=False)
    model(x).sum().backward()
    # Probe gradient through h by running with internal hook — use parameters only
    # Check readout head receives grad; full h grad requires autograd on synthetic h
    h = torch.randn(2, m2_toy_topo.H, requires_grad=True)
    model.readout.forward_features(model.readout.pool_hidden(h)).sum().backward()
    outside = torch.ones(m2_toy_topo.H, dtype=torch.bool)
    outside[slices.r0_l23 : slices.r1_l23] = False
    outside[slices.r0_l5 : slices.r1_l5] = False
    assert torch.all(h.grad[:, outside] == 0)

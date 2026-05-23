"""PMNISTBioModel forward and step-by-step consistency."""

from __future__ import annotations

import torch

from nn_model_biological.config import BioModelConfig
from nn_model_biological.common.task_model import PMNISTBioModel


def _build_toy_model(m2_toy_topo) -> PMNISTBioModel:
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell
    from nn_model_biological.config import BioCellConfig
    from nn_model_biological.common.bin_roles import (
        readout_slices_from_labels,
        row_mask_from_bins,
        thalamic_target_bin_indices,
    )
    from nn_model_biological.common.routing import LaminarReadout, ThalamicInputProjection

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
    return PMNISTBioModel(cell, thalamus, readout)


def test_forward_shape(m2_toy_topo) -> None:
    model = _build_toy_model(m2_toy_topo)
    x = torch.randn(3, 4, 4)
    logits = model(x)
    assert logits.shape == (3, 10)
    assert torch.isfinite(logits).all()


def test_unroll_matches_stepwise(m2_toy_topo) -> None:
    model = _build_toy_model(m2_toy_topo)
    x = torch.randn(2, 4, 4)
    drives = model.thalamus(x)
    h = model.initial_state(2)
    for t in range(4):
        h = model.cell(h, drives[:, t, :])
    logits_ref = model.readout(h)
    logits = model(x)
    assert torch.allclose(logits, logits_ref, atol=1e-5)


def test_from_artifacts_prod(prod_artifacts_dir) -> None:
    if prod_artifacts_dir is None:
        return
    cfg = BioModelConfig(input_dim=4)
    model = PMNISTBioModel.from_artifacts(prod_artifacts_dir, cfg, device="cpu")
    x = torch.randn(8, 196, 4)
    logits = model(x)
    assert logits.shape == (8, 10)
    assert torch.isfinite(logits).all()


def test_from_artifacts_cuda_matches_device(prod_artifacts_dir) -> None:
    if prod_artifacts_dir is None or not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    cfg = BioModelConfig(input_dim=16, pixels_per_step=16)
    model = PMNISTBioModel.from_artifacts(prod_artifacts_dir, cfg, device=dev)
    for name, p in model.named_parameters():
        assert p.device.type == "cuda", f"{name} on {p.device}"
    for name, b in model.named_buffers():
        assert b.device.type == "cuda", f"{name} on {b.device}"
    x = torch.randn(2, 49, 16, device=dev)
    logits = model(x)
    assert logits.device.type == "cuda"
    assert torch.isfinite(logits).all()

"""Tests for nn_model_biological.common.viz."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import torch

from nn_model_biological.config import BioCellConfig
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell
from nn_model_biological.common.viz import (
    downsample_matrix,
    gate_weight_decomposition,
    load_metrics_df,
    plastic_increment,
    plot_training_curves,
)


def test_plastic_increment_matches_diff_on_support(m2_toy_topo) -> None:
    cell = CorticallyGatedResidualGRUCell(m2_toy_topo, BioCellConfig(), device="cpu")
    stack = cell.gates_r
    with torch.no_grad():
        inc_w = plastic_increment(stack)
        dec = gate_weight_decomposition(cell, "r")
        support = stack.M_dense.bool()
        assert torch.allclose(inc_w[support], dec["diff_masked"][support], atol=1e-5)
        w_eff = stack.effective_W()
        assert torch.allclose(
            w_eff[support],
            (stack.W_bio + inc_w)[support],
            atol=1e-5,
        )


def test_plastic_increment_not_naive_subtraction_off_mask(m2_toy_topo) -> None:
    cell = CorticallyGatedResidualGRUCell(m2_toy_topo, BioCellConfig(), device="cpu")
    stack = cell.gates_r
    with torch.no_grad():
        naive = stack.effective_W() - stack.W_bio
        inc_w = plastic_increment(stack)
        off = ~stack.M_dense.bool()
        if off.any():
            assert torch.allclose(inc_w[off], torch.zeros_like(inc_w[off]))
        on = stack.M_dense.bool()
        assert torch.allclose(inc_w[on], naive[on], atol=1e-5)


def test_downsample_matrix_area_preserves_scale() -> None:
    w = torch.ones(64, 64)
    ds = downsample_matrix(w, size=32)
    assert ds.shape == (32, 32)
    assert abs(float(ds.mean()) - 1.0) < 0.05


def test_plot_training_curves_epoch0_nan(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(
        "epoch,train_loss,train_acc,val_loss,val_acc\n"
        "0,,,2.4,0.1\n"
        "1,1.5,0.3,1.2,0.4\n",
        encoding="utf-8",
    )
    df = load_metrics_df(tmp_path)
    fig = plot_training_curves(df)
    out = tmp_path / "curves.png"
    fig.savefig(out)
    assert out.stat().st_size > 500


def test_gate_decomposition_keys(m2_toy_topo) -> None:
    cell = CorticallyGatedResidualGRUCell(m2_toy_topo, BioCellConfig(), device="cpu")
    for gate in ("r", "z", "h"):
        dec = gate_weight_decomposition(cell, gate)
        assert set(dec.keys()) == {"W_bio", "incW", "W_eff", "diff_masked", "M_dense"}
        assert dec["W_bio"].shape == dec["incW"].shape

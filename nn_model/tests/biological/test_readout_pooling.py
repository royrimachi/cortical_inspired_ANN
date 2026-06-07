"""Laminar readout static slices and gradient isolation."""

from __future__ import annotations

import ast
import inspect

import torch

from nn_model_biological.common.bin_roles import readout_slices_from_labels
from nn_model_biological.common.routing import LaminarReadout


def test_readout_dim_matches_slices(m2_toy_topo) -> None:
    slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    ro = LaminarReadout(slices, num_classes=10)
    assert ro.d_ro == slices.d_ro
    assert ro.head.in_features == slices.d_ro


def test_readout_slices_are_ints(m2_toy_topo) -> None:
    slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    ro = LaminarReadout(slices)
    for name in ("_r0_l23", "_r1_l23", "_r0_l5", "_r1_l5"):
        assert isinstance(getattr(ro, name), int)


def test_readout_ignores_outside_bands(m2_toy_topo) -> None:
    slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    ro = LaminarReadout(slices)
    h = torch.randn(2, m2_toy_topo.H, requires_grad=True)
    logits0 = ro(h)
    h2 = h.detach().clone()
    h2.requires_grad_(True)
    # Perturb units outside readout bands
    outside = torch.ones(m2_toy_topo.H, dtype=torch.bool)
    outside[slices.r0_l23 : slices.r1_l23] = False
    outside[slices.r0_l5 : slices.r1_l5] = False
    h2.data[:, outside] += 10.0
    logits1 = ro(h2)
    assert torch.allclose(logits0, logits1)


def test_readout_grad_zero_outside_bands(m2_toy_topo) -> None:
    slices = readout_slices_from_labels(m2_toy_topo.offsets, m2_toy_topo.src_labels)
    ro = LaminarReadout(slices)
    h = torch.randn(2, m2_toy_topo.H, requires_grad=True)
    ro(h).sum().backward()
    assert h.grad is not None
    outside = torch.ones(m2_toy_topo.H, dtype=torch.bool)
    outside[slices.r0_l23 : slices.r1_l23] = False
    outside[slices.r0_l5 : slices.r1_l5] = False
    assert torch.all(h.grad[:, outside] == 0)


def test_pool_hidden_uses_colon_slicing() -> None:
    import textwrap

    src = textwrap.dedent(inspect.getsource(LaminarReadout.pool_hidden))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Slice):
                continue
            if isinstance(sl, ast.Constant) and isinstance(sl.value, bool):
                raise AssertionError("bool mask indexing forbidden in pool_hidden")
            if isinstance(node.value, ast.Attribute) and node.value.attr == "index_select":
                raise AssertionError("index_select forbidden in pool_hidden")


def test_prod_readout_dims(prod_topo) -> None:
    if prod_topo is None:
        return
    slices = readout_slices_from_labels(prod_topo.offsets, prod_topo.src_labels)
    n_l23 = slices.r1_l23 - slices.r0_l23
    n_l5 = slices.r1_l5 - slices.r0_l5
    assert slices.d_ro == n_l23 + n_l5
    assert slices.d_ro == 199

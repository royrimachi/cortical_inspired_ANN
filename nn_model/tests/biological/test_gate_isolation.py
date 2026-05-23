import torch

from nn_model_biological.common.bin_roles import column_mask_from_bins


def test_pv_only_affects_pre_r(toy_cell, toy_topo):
    offsets = toy_cell.offsets
    h = torch.zeros(1, toy_topo.H)
    s0, s1 = int(offsets[1]), int(offsets[2])
    h[0, s0:s1] = 2.0

    with torch.no_grad():
        pre_r = toy_cell.gates_r.project(h, toy_cell.col_mask_pv)
        pre_from_pc = toy_cell.gates_r.project(h, toy_cell.col_mask_pc)
    assert pre_r.abs().sum() > 0
    assert pre_from_pc.abs().sum() == 0

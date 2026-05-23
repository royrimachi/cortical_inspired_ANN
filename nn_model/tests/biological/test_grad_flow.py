import torch

from nn_model_biological.common.unroll import unroll_cell


def test_grad_flow_and_w_bio_frozen(toy_cell):
    h0 = torch.randn(2, toy_cell.H, requires_grad=True)
    drives = torch.randn(2, 3, toy_cell.H)
    seq, h_f = unroll_cell(toy_cell, h0, drives)
    loss = h_f.sum()
    loss.backward()
    assert toy_cell.gates_h.delta_theta.grad is not None
    assert toy_cell.gates_h.delta_theta.grad.abs().sum() > 0
    assert toy_cell.b_r.grad is not None
    assert toy_cell.gates_r.W_bio.grad is None

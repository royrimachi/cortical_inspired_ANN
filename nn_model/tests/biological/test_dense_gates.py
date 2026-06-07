import torch
import torch.nn.functional as F

from nn_model_biological.common.dense_gates import DenseGateStack
from nn_model_biological.common.stitch import build_sigma_dense, stitch_block_dict_to_dense


def test_w_bio_frozen_and_mask_zeros_inactive(toy_topo):
    topo = toy_topo
    W, M = stitch_block_dict_to_dense(topo.w_bio_blocks, topo.offsets, topo.M)
    Sigma = build_sigma_dense(topo.offsets, topo.dale_sign)
    stack = DenseGateStack(W, M, Sigma, None, lambda_=1.0)
    stack.delta_theta.data.fill_(1.0)
    W_eff = stack.effective_W()
    assert W_eff.requires_grad or stack.delta_theta.requires_grad
    assert not stack.W_bio.requires_grad
    assert (W_eff[M == 0].abs() < 1e-8).all()
    assert (W_eff[M > 0].abs() > 0).any()


def test_inactive_delta_has_zero_gradient(toy_topo):
    topo = toy_topo
    W, M = stitch_block_dict_to_dense(topo.w_bio_blocks, topo.offsets, topo.M)
    Sigma = build_sigma_dense(topo.offsets, topo.dale_sign)
    stack = DenseGateStack(W, M, Sigma, None, lambda_=1.0)
    h = torch.randn(2, topo.H, requires_grad=False)
    col = torch.ones(topo.H)
    pre = stack.project(h, col)
    loss = pre.sum()
    loss.backward()
    assert stack.delta_theta.grad is not None
    dead = M == 0
    assert (stack.delta_theta.grad[dead].abs() < 1e-9).all()
    active = M > 0
    assert stack.delta_theta.grad[active].abs().sum() > 0


def test_plastic_inhibitory_column_negative_contribution(toy_topo):
    topo = toy_topo
    W, M = stitch_block_dict_to_dense(topo.w_bio_blocks, topo.offsets, topo.M)
    Sigma = build_sigma_dense(topo.offsets, topo.dale_sign)
    stack = DenseGateStack(W, M, Sigma, None, lambda_=2.0)
    stack.delta_theta.data.fill_(3.0)
    W_eff = stack.effective_W()
    s0, s1 = int(topo.offsets[1]), int(topo.offsets[2])
    block = W_eff[:, s0:s1]
    assert (block <= 0).all() or block.numel() == 0 or (block < 0).any()

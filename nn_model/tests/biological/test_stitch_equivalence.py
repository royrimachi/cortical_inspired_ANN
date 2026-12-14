import torch
from nn_model_biological.common.stitch import (
    block_dict_reference_matmul,
    stitch_block_dict_to_dense,
)


def test_stitched_matches_block_loop(toy_topo):
    topo = toy_topo
    W, M = stitch_block_dict_to_dense(topo.w_bio_blocks, topo.offsets, topo.M)
    h = torch.randn(3, topo.H)
    ref = block_dict_reference_matmul(h, topo.w_bio_blocks, topo.offsets, topo.M)
    dense = h @ W.T
    assert torch.allclose(ref, dense, atol=1e-5)

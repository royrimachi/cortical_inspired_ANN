import torch


def test_cell_forward_shapes(toy_cell):
    h = torch.zeros(4, toy_cell.H)
    out = toy_cell(h)
    assert out.shape == (4, toy_cell.H)


def test_aux_bounds(toy_cell):
    h = torch.randn(2, toy_cell.H)
    out, aux = toy_cell(h, return_aux=True)
    assert ((aux["r"] >= 0) & (aux["r"] <= 1)).all()
    assert ((aux["z"] >= 0) & (aux["z"] <= 1)).all()
    assert aux["h_tilde"].abs().max() <= 1.0 + 1e-6


def test_prod_cell_smoke(prod_topo):
    if prod_topo is None:
        return
    from nn_model_biological.config import BioCellConfig
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

    cell = CorticallyGatedResidualGRUCell(prod_topo, BioCellConfig(fan_in_normalize=True))
    h = torch.randn(4, prod_topo.H)
    out = cell(h)
    assert out.shape == (4, 512)


def test_no_dale_plastic_variant_builds(toy_topo):
    from nn_model_biological.config import BioCellConfig
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

    cfg = BioCellConfig(
        cell_type="gru_bio_no_dale_plastic",
        enforce_plastic_dale=False,
    )
    cell = CorticallyGatedResidualGRUCell(toy_topo, cfg, device="cpu")
    h = torch.randn(2, toy_topo.H)
    out = cell(h)
    assert out.shape == (2, toy_topo.H)
    assert cell.gates_r.enforce_plastic_dale is False
    assert cell.gates_z.enforce_plastic_dale is False
    assert cell.gates_h.enforce_plastic_dale is False


def test_shared_weff_variant_reduces_trainables(toy_topo):
    from nn_model_biological.config import BioCellConfig
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

    base_cfg = BioCellConfig(cell_type="gru_bio")
    shared_cfg = BioCellConfig(
        cell_type="gru_bio_shared_weff",
        share_recurrent_stack_across_gates=True,
    )
    base = CorticallyGatedResidualGRUCell(toy_topo, base_cfg, device="cpu")
    shared = CorticallyGatedResidualGRUCell(toy_topo, shared_cfg, device="cpu")
    h = torch.randn(3, toy_topo.H)
    out = shared(h)
    assert out.shape == (3, toy_topo.H)
    assert shared.share_recurrent_stack_across_gates is True
    assert shared.gates_r is shared.gates_z is shared.gates_h
    n_base = sum(p.numel() for p in base.parameters() if p.requires_grad)
    n_shared = sum(p.numel() for p in shared.parameters() if p.requires_grad)
    assert n_shared < n_base

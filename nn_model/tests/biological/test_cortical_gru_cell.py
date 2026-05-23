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

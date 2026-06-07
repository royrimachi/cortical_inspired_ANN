import torch


def test_z_zero_preserves_decay(toy_cell):
    h = torch.ones(1, toy_cell.H)
    with torch.no_grad():
        toy_cell.gates_z.delta_theta.fill_(-50.0)
        toy_cell.b_z.fill_(-20.0)
    out, aux = toy_cell(h, return_aux=True)
    assert aux["z"].mean() < 0.05
    expected = h + toy_cell.alpha.view(1, -1) * (
        aux["z"] * aux["h_tilde"] - (1 - aux["r"]) * h
    )
    assert torch.allclose(out, expected, atol=1e-5)

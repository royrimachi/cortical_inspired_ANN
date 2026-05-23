import torch


def test_reset_open_at_init(toy_cell):
    h = torch.zeros(2, toy_cell.H)
    _, aux = toy_cell(h, return_aux=True)
    assert aux["r"].mean().item() > 0.85

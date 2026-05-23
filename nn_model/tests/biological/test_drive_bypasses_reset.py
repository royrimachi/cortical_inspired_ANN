import torch


def test_drive_not_masked_by_r(toy_cell):
    h = torch.zeros(1, toy_cell.H)
    drive = torch.ones(1, toy_cell.H) * 5.0
    with torch.no_grad():
        toy_cell.b_r.fill_(-10.0)
    _, aux = toy_cell(h, drive=drive, return_aux=True)
    assert aux["r"].mean().item() < 0.1
    assert aux["h_tilde"].abs().mean().item() > 0.5

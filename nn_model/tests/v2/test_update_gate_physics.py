import torch


def test_update_gate_locked_unlocked():
    g_sst = torch.tensor([-12.0])
    g_vip = torch.tensor([0.0])
    z_lock = torch.sigmoid(g_sst - g_vip)
    assert z_lock.item() < 0.01

    g_sst = torch.tensor([-10.0])
    g_vip = torch.tensor([-15.0])
    z_unlock = torch.sigmoid(g_sst - g_vip)
    assert z_unlock.item() > 0.99


def test_cell_exposes_g_sst_g_vip(toy_cell):
    h = torch.randn(1, toy_cell.H)
    _, aux = toy_cell(h, return_aux=True)
    assert aux["g_sst"].shape == aux["g_vip"].shape == (1, toy_cell.H)

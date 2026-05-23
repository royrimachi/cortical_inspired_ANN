"""RNN baseline smoke tests."""

from __future__ import annotations

import torch

from nn_model_artificial.model import BaselineRNNModel
from nn_model_artificial.param_match import count_baseline_params, solve_hidden_size


def test_rnn_forward() -> None:
    m = BaselineRNNModel(16, 32, num_classes=10)
    x = torch.randn(2, 49, 16)
    y = m(x)
    assert y.shape == (2, 10)


def test_rnn_solve_hidden_size() -> None:
    h, n, d = solve_hidden_size(100_000, model_type="rnn", input_dim=16)
    assert 50 <= h <= 500
    assert abs(n - 100_000) / 100_000 < 0.05

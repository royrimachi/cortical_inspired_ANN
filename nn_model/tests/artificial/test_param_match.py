"""Parameter matching for artificial GRU."""

from __future__ import annotations

from nn_model_artificial.model import BaselineGRUModel
from nn_model_artificial.param_match import count_trainable_parameters, solve_hidden_size


def test_baseline_forward_shape() -> None:
    import torch

    m = BaselineGRUModel(4, 32, num_classes=10)
    x = torch.randn(2, 5, 4)
    y = m(x)
    assert y.shape == (2, 10)


def test_solve_hidden_size_near_target() -> None:
    target = 798_160
    h, actual, delta = solve_hidden_size(target, input_dim=16, num_classes=10)
    assert 300 <= h <= 450
    assert abs(actual - target) / target < 0.02


def test_count_trainable_positive() -> None:
    m = BaselineGRUModel(16, 64)
    assert count_trainable_parameters(m) > 0

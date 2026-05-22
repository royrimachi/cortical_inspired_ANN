"""Parameter counting and hidden-size search for fair V2 comparison."""

from __future__ import annotations

import torch.nn as nn

from nn_model_artificial.model import BaselineGRUModel


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_baseline_params(
    hidden_size: int,
    *,
    input_dim: int,
    num_classes: int = 10,
) -> int:
    m = BaselineGRUModel(input_dim, hidden_size, num_classes=num_classes)
    return count_trainable_parameters(m)


def solve_hidden_size(
    target_params: int,
    *,
    input_dim: int,
    num_classes: int = 10,
    h_min: int = 32,
    h_max: int = 2048,
) -> tuple[int, int, int]:
    """Binary-search H so BaselineGRUModel trainable count ~= target.

    Returns (hidden_size, actual_count, abs_delta).
    """
    target = int(target_params)
    lo, hi = int(h_min), int(h_max)
    best_h = lo
    best_n = count_baseline_params(lo, input_dim=input_dim, num_classes=num_classes)
    best_delta = abs(best_n - target)

    while lo <= hi:
        mid = (lo + hi) // 2
        n = count_baseline_params(mid, input_dim=input_dim, num_classes=num_classes)
        delta = abs(n - target)
        if delta < best_delta:
            best_delta = delta
            best_h = mid
            best_n = n
        if n < target:
            lo = mid + 1
        elif n > target:
            hi = mid - 1
        else:
            return mid, n, 0

    for h in (best_h - 1, best_h + 1):
        if h_min <= h <= h_max:
            n = count_baseline_params(h, input_dim=input_dim, num_classes=num_classes)
            delta = abs(n - target)
            if delta < best_delta:
                best_h, best_n, best_delta = h, n, delta
    return best_h, best_n, best_delta

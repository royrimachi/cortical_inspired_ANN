"""Loader contract: same kwargs as v2.data and reproducible shuffle under seed_all."""

from __future__ import annotations

import inspect

import torch

from nn_model_artificial.data import PMNISTCache, make_loaders
from nn_model_artificial.device import seed_all


def test_make_loaders_shuffle_reproducible_under_seed_all() -> None:
    n, t, d = 64, 4, 4
    u = torch.randn(n, t, d)
    y = torch.randint(0, 10, (n,))
    cache = PMNISTCache(u, y, u[:16], y[:16], u[:16], y[:16], 4, d, t)

    seed_all(99)
    l1, _, _ = make_loaders(cache, batch_size=16, device=None)
    b1 = next(iter(l1))[0].clone()

    seed_all(99)
    l2, _, _ = make_loaders(cache, batch_size=16, device=None)
    b2 = next(iter(l2))[0]
    assert torch.equal(b1, b2)


def test_make_loaders_matches_v2_dataloader_kwargs() -> None:
    """make_loaders in artificial must mirror v2.data (train shuffle=True, val/test False)."""
    from nn_model_biological.common.data import make_loaders as v2_make

    v2_src = inspect.getsource(v2_make)
    art_src = inspect.getsource(make_loaders)
    assert "shuffle=True" in v2_src and "shuffle=True" in art_src
    assert "shuffle=False" in v2_src and "shuffle=False" in art_src
    assert "pin_memory=pin" in v2_src and "pin_memory=pin" in art_src

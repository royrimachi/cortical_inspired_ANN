"""Tests for artifacts-only cortical ledger."""

from __future__ import annotations

from pathlib import Path

import pytest

from nn_model.benchmark.param_ledger import cortical_ledger_from_artifacts
from nn_model_biological.config import BioCellConfig


def _artifacts_dir() -> Path:
    cfg = BioCellConfig()
    return Path(cfg.artifacts_dir)


@pytest.mark.parametrize(
    ("p", "a", "b"),
    [
        (16, 798_160, 120_465),
        (28, 804_304, 123_105),
    ],
)
def test_cortical_ledger_from_artifacts_golden(p: int, a: int, b: int) -> None:
    art = _artifacts_dir()
    if not art.is_dir():
        pytest.skip(f"artifacts not present: {art}")
    led = cortical_ledger_from_artifacts(art, pixels_per_step=p)
    assert led.trainable == a
    assert led.gradient_active == b

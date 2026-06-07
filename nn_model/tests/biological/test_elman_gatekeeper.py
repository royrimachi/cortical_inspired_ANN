"""Elman (RNN-bio) gatekeeper uses relaxed grid target (not strict 0.90)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nn_model_biological.common.experiment import (
    GATE_TARGET_ACC_GRID,
    gatekeeper_target_for_cell,
    run_gatekeeper,
)


def test_gatekeeper_target_elman_is_grid() -> None:
    assert gatekeeper_target_for_cell("rnn_bio") == GATE_TARGET_ACC_GRID
    assert gatekeeper_target_for_cell("gru_bio") == 0.90


@pytest.mark.slow
def test_elman_gatekeeper_grid_pass_cpu(prod_artifacts_dir: Path | None) -> None:
    if prod_artifacts_dir is None:
        pytest.skip("no prod artifacts")
    gate = run_gatekeeper(
        artifacts_dir=prod_artifacts_dir,
        cell_type="rnn_bio",
        max_steps=600,
    )
    assert gate.get("passed") is True, gate
    assert float(gate["final_acc"]) >= GATE_TARGET_ACC_GRID

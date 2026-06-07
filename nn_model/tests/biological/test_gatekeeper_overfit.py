"""Gatekeeper fixed-batch overfit reaches high accuracy."""

from __future__ import annotations

from pathlib import Path

import pytest

from nn_model_biological.common.experiment import GATE_STEPS, GATE_TARGET_ACC_STRICT, run_gatekeeper


@pytest.mark.slow
def test_gatekeeper_strict_overfit_cpu(prod_artifacts_dir: Path | None) -> None:
    if prod_artifacts_dir is None:
        pytest.skip("cortical_v2_prep artifacts not found")
    gate = run_gatekeeper(
        artifacts_dir=prod_artifacts_dir,
        device="cpu",
        max_steps=GATE_STEPS,
        target_acc=GATE_TARGET_ACC_STRICT,
        seed=0,
        log_every=200,
    )
    assert gate.get("loss_finite"), gate
    assert float(gate["final_acc"]) >= GATE_TARGET_ACC_STRICT, gate
    assert int(gate["steps_used"]) < GATE_STEPS, gate

"""CUDA gatekeeper overfit (requires GPU). Run: pytest -m gpu tests/biological/test_gatekeeper_cuda.py"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nn_model_biological.common.experiment import GATE_STEPS, GATE_TARGET_ACC_STRICT, run_gatekeeper

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.slow
def test_gatekeeper_strict_overfit_cuda(prod_artifacts_dir: Path | None) -> None:
    if prod_artifacts_dir is None:
        pytest.skip("cortical_v2_prep artifacts not found")
    gate = run_gatekeeper(
        artifacts_dir=prod_artifacts_dir,
        device="cuda",
        max_steps=GATE_STEPS,
        target_acc=GATE_TARGET_ACC_STRICT,
        seed=0,
        log_every=100,
    )
    assert gate.get("loss_finite"), gate
    assert float(gate["final_acc"]) >= GATE_TARGET_ACC_STRICT, gate

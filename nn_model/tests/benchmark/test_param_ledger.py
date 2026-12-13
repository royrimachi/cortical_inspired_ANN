"""Parameter ledger A/B/C."""

from __future__ import annotations

from nn_model.benchmark.param_ledger import (
    ledger_artificial,
    ledger_cortical,
    match_target_count,
)
from nn_model.benchmark.refs import resolve_cortical_ref
from nn_model_artificial.model import BaselineGRUModel
from nn_model_biological.common.eval import load_run_config
from nn_model_biological.common.task_model import PMNISTBioModel


def test_artificial_ledger_a_equals_b() -> None:
    m = BaselineGRUModel(16, 64)
    led = ledger_artificial(m, family="gru")
    assert led.trainable == led.gradient_active
    assert led.trainable > 0


def test_rnn_param_match_near_cortical(cortical_refs: dict[str, str]) -> None:
    from nn_model_artificial.param_match import solve_hidden_size

    cortical_dir = resolve_cortical_ref("p16_cortical", cortical_refs)
    cfg, _ = load_run_config(cortical_dir)
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    target = ledger_cortical(model).trainable
    for mt in ("gru", "rnn"):
        h, actual, delta = solve_hidden_size(target, model_type=mt, input_dim=16)
        assert abs(actual - target) / target < 0.02


def test_match_target_count_from_ledger(cortical_refs: dict[str, str]) -> None:
    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", cortical_refs)
    cfg, _ = load_run_config(cortical_dir)
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    led = ledger_cortical(model)
    a = match_target_count(led, "trainable_A")
    b = match_target_count(led, "gradient_active_B")
    assert isinstance(a, int) and isinstance(b, int)
    assert a == led.trainable
    assert b == led.gradient_active
    assert b < a


def test_b_match_hidden_size_near_cortical_b(cortical_refs: dict[str, str]) -> None:
    from nn_model_artificial.param_match import solve_hidden_size

    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", cortical_refs)
    cfg, _ = load_run_config(cortical_dir)
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    target_b = match_target_count(ledger_cortical(model), "gradient_active_B")
    for mt in ("gru", "rnn"):
        h, actual, _delta = solve_hidden_size(target_b, model_type=mt, input_dim=16)
        assert abs(actual - target_b) / target_b < 0.02
        assert 32 <= h <= 2048


def test_cortical_b_leq_a(cortical_refs: dict[str, str]) -> None:
    cortical_dir = resolve_cortical_ref("p16_cortical", cortical_refs)
    cfg, _ = load_run_config(cortical_dir)
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    led = ledger_cortical(model)
    assert led.gradient_active <= led.trainable
    assert led.total_storage > led.trainable

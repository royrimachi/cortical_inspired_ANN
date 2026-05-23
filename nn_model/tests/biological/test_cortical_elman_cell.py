"""Cortical Elman (RNN-bio) cell smoke tests."""

from __future__ import annotations

import torch

from nn_model.benchmark.param_ledger import ledger_cortical
from nn_model.benchmark.refs import load_refs, resolve_cortical_ref
from nn_model_biological.config import BioCellConfig, BioModelConfig
from nn_model_biological.rnn_bio.cell import CorticalElmanCell
from nn_model_biological.common.eval import load_run_config
from nn_model_biological.common.task_model import PMNISTBioModel


def test_elman_forward_shape() -> None:
    cfg = BioCellConfig(cell_type="rnn_bio")
    cell = CorticalElmanCell.from_artifacts(cfg.artifacts_dir, cfg, device="cpu")
    h = torch.zeros(4, cell.H)
    drive = torch.randn(4, cell.H)
    h2 = cell(h, drive)
    assert h2.shape == (4, cell.H)


def test_elman_model_from_artifacts() -> None:
    cfg = BioModelConfig(cell=BioCellConfig(cell_type="rnn_bio"))
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    x = torch.randn(2, 49, 16)
    logits = model(x)
    assert logits.shape == (2, 10)


def test_elman_ledger_counts_p16() -> None:
    refs = load_refs()
    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", refs)
    v2_cfg, _ = load_run_config(cortical_dir)
    gru_cfg = BioModelConfig(cell=v2_cfg.cell)
    elman_cfg = BioModelConfig(
        cell=BioCellConfig(
            artifacts_dir=v2_cfg.cell.artifacts_dir,
            cell_type="rnn_bio",
        )
    )
    gru = PMNISTBioModel.from_artifacts(gru_cfg.cell.artifacts_dir, gru_cfg, device="cpu")
    elman = PMNISTBioModel.from_artifacts(elman_cfg.cell.artifacts_dir, elman_cfg, device="cpu")
    led_g = ledger_cortical(gru)
    led_e = ledger_cortical(elman)
    assert led_g.trainable == 798_160
    assert led_g.gradient_active == 347_283
    assert led_e.trainable == 272_848
    assert led_e.gradient_active == 119_441
    assert led_e.breakdown["plasticity_forward_pc_mask"] == 89_844


def test_config_roundtrip_cell_type(tmp_path) -> None:
    import json

    from nn_model_biological.common.eval import load_run_config

    cfg = BioModelConfig(cell=BioCellConfig(cell_type="rnn_bio"))
    payload = {
        "cell": {
            "artifacts_dir": str(cfg.cell.artifacts_dir),
            "cell_type": "rnn_bio",
        },
        "cell_type": "rnn_bio",
        "input_dim": 16,
        "pixels_per_step": 16,
        "readout_pool": "last",
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    loaded, _ = load_run_config(run_dir)
    assert loaded.cell.cell_type == "rnn_bio"

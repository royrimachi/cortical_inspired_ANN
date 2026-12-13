"""Cortical Elman (RNN-bio) cell smoke tests."""

from __future__ import annotations

import pytest
import torch
from nn_model.benchmark.param_ledger import ledger_cortical
from nn_model.benchmark.refs import resolve_cortical_ref
from nn_model_biological.common.eval import load_run_config
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig, BioModelConfig
from nn_model_biological.rnn_bio.cell import CorticalElmanCell

_DEFAULT_H512_TOPO = BioCellConfig().artifacts_dir / "topology.pt"
_REQUIRES_H512_ARTIFACTS = pytest.mark.skipif(
    not _DEFAULT_H512_TOPO.is_file(),
    reason=f"legacy H512 artifacts not built: {_DEFAULT_H512_TOPO}",
)


@_REQUIRES_H512_ARTIFACTS
def test_elman_forward_shape() -> None:
    cfg = BioCellConfig(cell_type="rnn_bio")
    cell = CorticalElmanCell.from_artifacts(cfg.artifacts_dir, cfg, device="cpu")
    h = torch.zeros(4, cell.H)
    drive = torch.randn(4, cell.H)
    h2 = cell(h, drive)
    assert h2.shape == (4, cell.H)


@_REQUIRES_H512_ARTIFACTS
def test_elman_model_from_artifacts() -> None:
    cfg = BioModelConfig(cell=BioCellConfig(cell_type="rnn_bio"))
    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    x = torch.randn(2, 49, 16)
    logits = model(x)
    assert logits.shape == (2, 10)


def test_elman_ledger_counts_p16(cortical_refs: dict[str, str]) -> None:
    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", cortical_refs)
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
    assert led_g.gradient_active == 120_465
    assert led_e.trainable == 272_848
    assert led_e.gradient_active == 95_876
    assert led_e.breakdown["plasticity_gradient_active"] == 89_844
    assert led_e.breakdown["rnn_variant"] == "pc"


@_REQUIRES_H512_ARTIFACTS
def test_elman_full_forward_shape() -> None:
    cfg = BioCellConfig(cell_type="rnn_bio_full")
    cell = CorticalElmanCell.from_artifacts(
        cfg.artifacts_dir, cfg, recurrence_mode="full", device="cpu"
    )
    h = torch.zeros(4, cell.H)
    drive = torch.randn(4, cell.H)
    h2 = cell(h, drive)
    assert h2.shape == (4, cell.H)
    assert cell.recurrence_mode == "full"


@_REQUIRES_H512_ARTIFACTS
def test_elman_full_col_mask_all_ones() -> None:
    cfg = BioCellConfig(cell_type="rnn_bio_full")
    cell = CorticalElmanCell.from_artifacts(
        cfg.artifacts_dir, cfg, recurrence_mode="full", device="cpu"
    )
    assert cell.col_mask_rec.shape == (cell.H,)
    assert torch.all(cell.col_mask_rec > 0.5).item()


def test_elman_full_plasticity_greater_than_pc(cortical_refs: dict[str, str]) -> None:
    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", cortical_refs)
    v2_cfg, _ = load_run_config(cortical_dir)
    pc_cfg = BioModelConfig(
        cell=BioCellConfig(
            artifacts_dir=v2_cfg.cell.artifacts_dir,
            cell_type="rnn_bio",
        )
    )
    full_cfg = BioModelConfig(
        cell=BioCellConfig(
            artifacts_dir=v2_cfg.cell.artifacts_dir,
            cell_type="rnn_bio_full",
        )
    )
    pc = PMNISTBioModel.from_artifacts(pc_cfg.cell.artifacts_dir, pc_cfg, device="cpu")
    full = PMNISTBioModel.from_artifacts(full_cfg.cell.artifacts_dir, full_cfg, device="cpu")
    led_pc = ledger_cortical(pc)
    led_full = ledger_cortical(full)
    fwd_pc = led_pc.breakdown["plasticity_gradient_active"]
    fwd_full = led_full.breakdown["plasticity_gradient_active"]
    assert fwd_full > fwd_pc
    assert fwd_pc == 89_844


def test_elman_full_ledger_counts_p16(cortical_refs: dict[str, str]) -> None:
    cortical_dir = resolve_cortical_ref("p16_cortical_50ep", cortical_refs)
    v2_cfg, _ = load_run_config(cortical_dir)
    full_cfg = BioModelConfig(
        cell=BioCellConfig(
            artifacts_dir=v2_cfg.cell.artifacts_dir,
            cell_type="rnn_bio_full",
        )
    )
    full = PMNISTBioModel.from_artifacts(full_cfg.cell.artifacts_dir, full_cfg, device="cpu")
    led = ledger_cortical(full)
    m_nnz = led.breakdown["M_dense_nnz"]
    assert led.trainable == 272_848
    assert led.gradient_active == 119_441
    assert led.breakdown["plasticity_gradient_active"] == m_nnz
    assert led.breakdown["rnn_variant"] == "full"
    assert led.family == "rnn_bio_full"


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

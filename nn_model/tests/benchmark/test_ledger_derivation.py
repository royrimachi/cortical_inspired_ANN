"""Ledger component sums must match ledger_cortical() (thesis §9.1.1)."""

from __future__ import annotations

import pytest
from nn_model.benchmark.param_ledger import _plastic_nnz_m_and_col, ledger_cortical
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig, BioModelConfig

H = 512
P = 16
C = 10

_DEFAULT_H512_TOPO = BioCellConfig().artifacts_dir / "topology.pt"
pytestmark = pytest.mark.skipif(
    not _DEFAULT_H512_TOPO.is_file(),
    reason=f"legacy H512 artifacts not built: {_DEFAULT_H512_TOPO}",
)


def _gru_model() -> PMNISTBioModel:
    cfg = BioModelConfig(cell=BioCellConfig(cell_type="gru_bio"))
    return PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")


def test_gru_ledger_golden_p16() -> None:
    m = _gru_model()
    led = ledger_cortical(m)
    assert led.trainable == 798_160
    assert led.gradient_active == 120_465
    assert led.trainable - led.gradient_active == 677_695


def test_gru_ledger_component_sums_p16() -> None:
    m = _gru_model()
    cell = m.cell
    thal = m.thalamus
    readout = m.readout

    m_nnz = int((cell.gates_r.M_dense > 0.5).sum().item())
    thal_rows = int(thal.row_mask.sum().item())
    d_ro = int(readout.d_ro)
    readout_n = int(d_ro * C + C)

    plastic = (
        _plastic_nnz_m_and_col(cell.gates_r, cell.col_mask_pv)
        + _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_sst)
        + _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_vip)
        + _plastic_nnz_m_and_col(cell.gates_h, cell.col_mask_pc)
    )
    a = 3 * H * H + 3 * H + H * P + readout_n
    b = plastic + 3 * H + thal_rows * P + readout_n

    assert ledger_cortical(m).trainable == a
    assert ledger_cortical(m).gradient_active == b
    assert plastic == m_nnz
    assert a - b == 3 * H * H - m_nnz + (H * P - thal_rows * P)

    w_eff = thal.effective_W()
    assert int((w_eff != 0).sum().item()) == thal_rows * P


def test_gru_per_gate_mask_nnz_partition() -> None:
    m = _gru_model()
    cell = m.cell
    m_nnz = int((cell.gates_r.M_dense > 0.5).sum().item())
    r_pv = _plastic_nnz_m_and_col(cell.gates_r, cell.col_mask_pv)
    z_sst = _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_sst)
    z_vip = _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_vip)
    h_pc = _plastic_nnz_m_and_col(cell.gates_h, cell.col_mask_pc)
    assert r_pv == 11_133
    assert z_sst == 6_790
    assert z_vip == 5_642
    assert h_pc == 89_844
    assert r_pv + z_sst + z_vip + h_pc == m_nnz


def test_elman_pc_ledger_golden_p16() -> None:
    cfg = BioModelConfig(cell=BioCellConfig(cell_type="rnn_bio"))
    m = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    led = ledger_cortical(m)
    thal_rows = int(m.thalamus.row_mask.sum().item())
    readout_n = int(m.readout.d_ro * C + C)
    plastic = _plastic_nnz_m_and_col(m.cell.gates_rec, m.cell.col_mask_rec)
    assert plastic == 89_844
    assert led.trainable == H * H + H + H * P + readout_n
    assert led.gradient_active == plastic + H + thal_rows * P + readout_n
    assert led.trainable == 272_848
    assert led.gradient_active == 95_876


def test_elman_full_ledger_golden_p16() -> None:
    cfg = BioModelConfig(cell=BioCellConfig(cell_type="rnn_bio_full"))
    m = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device="cpu")
    led = ledger_cortical(m)
    thal_rows = int(m.thalamus.row_mask.sum().item())
    readout_n = int(m.readout.d_ro * C + C)
    m_nnz = int((m.cell.gates_rec.M_dense > 0.5).sum().item())
    plastic = _plastic_nnz_m_and_col(m.cell.gates_rec, m.cell.col_mask_rec)
    assert plastic == m_nnz == 113_409
    assert led.trainable == 272_848
    assert led.gradient_active == m_nnz + H + thal_rows * P + readout_n
    assert led.gradient_active == 119_441

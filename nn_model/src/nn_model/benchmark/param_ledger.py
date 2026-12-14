"""Parameter accounting: trainable (A), gradient-active (B), total storage (C)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

ModelFamily = Literal["cortical", "gru", "rnn"]
MatchTarget = Literal["trainable_A", "gradient_active_B"]


@dataclass(frozen=True)
class ParamLedger:
    """Three views of model size for fair comparison reporting."""

    family: str
    trainable: int  # A: requires_grad
    gradient_active: int  # B: structurally affects forward / gets non-zero grad
    total_storage: int  # C: all parameters + registered buffers
    breakdown: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_ab_dict(self, *, include_storage: bool = False) -> dict[str, Any]:
        """User-facing ledger (A/B only by default)."""
        out: dict[str, Any] = {
            "family": self.family,
            "trainable_A": self.trainable,
            "gradient_active_B": self.gradient_active,
            "A_minus_B": self.trainable - self.gradient_active,
            "breakdown": self.breakdown,
        }
        if include_storage:
            out["total_storage_C"] = self.total_storage
        return out


def _total_storage(module: nn.Module) -> int:
    n = sum(p.numel() for p in module.parameters())
    n += sum(b.numel() for b in module.buffers())
    return int(n)


def _trainable(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def match_target_count(ledger: ParamLedger, target: MatchTarget | str) -> int:
    """Resolve numeric match target from a ParamLedger (int fields, not dict)."""
    key = str(target)
    if key == "gradient_active_B":
        return int(ledger.gradient_active)
    if key in ("trainable_A", "trainable"):
        return int(ledger.trainable)
    raise ValueError(f"param_match_target must be trainable_A or gradient_active_B, got {target!r}")


def ledger_artificial(model: nn.Module, *, family: str) -> ParamLedger:
    """GRU/RNN baselines: A ≈ B (dense recurrence)."""
    a = _trainable(model)
    return ParamLedger(
        family=family,
        trainable=a,
        gradient_active=a,
        total_storage=_total_storage(model),
        breakdown={
            "trainable_all": a,
        },
    )


def _plastic_nnz_m_and_col(stack, col_mask: torch.Tensor) -> int:
    m_pos = stack.M_dense > 0.5
    col_active = col_mask.view(1, -1) > 0.5
    return int((m_pos & col_active).sum().item())


def ledger_cortical(model: nn.Module) -> ParamLedger:
    """Cortical column: frozen W_bio buffers; masked plasticity."""
    from nn_model_biological.common.task_model import PMNISTBioModel
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell
    from nn_model_biological.rnn_bio.cell import CorticalElmanCell

    if not isinstance(model, PMNISTBioModel):
        raise TypeError(f"expected PMNISTBioModel, got {type(model)}")

    cell = model.cell
    if isinstance(cell, CorticalElmanCell):
        return _ledger_cortical_elman(model, cell)
    if not isinstance(cell, CorticallyGatedResidualGRUCell):
        raise TypeError(f"unsupported cell type {type(cell)}")

    thalamus = model.thalamus
    readout = model.readout
    H = int(cell.H)

    # Plasticity: only M_dense > 0 positions per gate (nnz must match across gates)
    m_nnz_per_gate: list[int] = []
    for gate in ("gates_r", "gates_z", "gates_h"):
        stack = getattr(cell, gate)
        m_nnz_per_gate.append(int((stack.M_dense > 0.5).sum().item()))
    if len(set(m_nnz_per_gate)) != 1:
        raise ValueError(
            f"M_dense nnz differs across gates: {dict(zip(('r', 'z', 'h'), m_nnz_per_gate, strict=False))}"
        )
    m_nnz = m_nnz_per_gate[0]
    plastic_r_pv = _plastic_nnz_m_and_col(cell.gates_r, cell.col_mask_pv)
    plastic_z_sst = _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_sst)
    plastic_z_vip = _plastic_nnz_m_and_col(cell.gates_z, cell.col_mask_vip)
    plastic_h_pc = _plastic_nnz_m_and_col(cell.gates_h, cell.col_mask_pc)
    plastic_active = plastic_r_pv + plastic_z_sst + plastic_z_vip + plastic_h_pc

    gate_biases = 3 * H
    thal_rows = int(thalamus.row_mask.sum().item())
    thal_active = thal_rows * int(thalamus.input_dim)
    readout_active = sum(p.numel() for p in readout.parameters() if p.requires_grad)

    b = int(plastic_active + gate_biases + thal_active + readout_active)
    a = _trainable(model)
    c = _total_storage(model)

    w_bio_storage = 0
    for gate in ("gates_r", "gates_z", "gates_h"):
        stack = getattr(cell, gate)
        w_bio_storage += int(stack.W_bio.numel())
        w_bio_storage += int(stack.M_dense.numel())
        w_bio_storage += int(stack.Sigma_dense.numel())

    breakdown = {
        "plasticity_gradient_active": plastic_active,
        "plasticity_r_pv": plastic_r_pv,
        "plasticity_z_sst": plastic_z_sst,
        "plasticity_z_vip": plastic_z_vip,
        "plasticity_h_pc": plastic_h_pc,
        "plasticity_mask_slots_3x_nnz": 3 * m_nnz,
        "gate_biases": gate_biases,
        "thalamic_active": thal_active,
        "readout": readout_active,
        "trainable_total_A": a,
        "frozen_W_bio_and_masks_x3": w_bio_storage,
        "M_dense_nnz_per_gate": m_nnz,
    }

    return ParamLedger(
        family="cortical",
        trainable=a,
        gradient_active=b,
        total_storage=c,
        breakdown=breakdown,
    )


def _ledger_cortical_elman(model: nn.Module, cell: Any) -> ParamLedger:
    """RNN-bio (CorticalElmanCell) ledger."""
    from nn_model_biological.common.task_model import PMNISTBioModel

    assert isinstance(model, PMNISTBioModel)
    thalamus = model.thalamus
    readout = model.readout
    H = int(cell.H)
    stack = cell.gates_rec
    m_nnz = int((stack.M_dense > 0.5).sum().item())

    plastic_active = _plastic_nnz_m_and_col(stack, cell.col_mask_rec)
    rnn_variant = str(cell.recurrence_mode)

    gate_biases = H
    thal_rows = int(thalamus.row_mask.sum().item())
    thal_active = thal_rows * int(thalamus.input_dim)
    readout_active = sum(p.numel() for p in readout.parameters() if p.requires_grad)

    b = int(plastic_active + gate_biases + thal_active + readout_active)
    a = _trainable(model)
    c = _total_storage(model)

    w_bio_storage = (
        int(stack.W_bio.numel()) + int(stack.M_dense.numel()) + int(stack.Sigma_dense.numel())
    )

    breakdown = {
        "plasticity_gradient_active": plastic_active,
        "plasticity_M_dense_nnz": m_nnz,
        "gate_biases": gate_biases,
        "thalamic_active": thal_active,
        "readout": readout_active,
        "trainable_total_A": a,
        "frozen_W_bio_and_masks": w_bio_storage,
        "M_dense_nnz": m_nnz,
        "rnn_variant": rnn_variant,
        "recurrence_mode": rnn_variant,
        "cell_type": str(cell.cfg.cell_type),
    }

    return ParamLedger(
        family=f"rnn_bio_{rnn_variant}",
        trainable=a,
        gradient_active=b,
        total_storage=c,
        breakdown=breakdown,
    )


def ledger_for_model(model: nn.Module, family: ModelFamily) -> ParamLedger:
    if family == "cortical":
        return ledger_cortical(model)
    return ledger_artificial(model, family=family)


def build_cortical_from_run(run_dir: Any, *, device: str = "cpu") -> nn.Module:
    from pathlib import Path

    from nn_model_biological.common.eval import load_model_from_run

    model, _cfg, _dev, _cache, _perm, _meta = load_model_from_run(
        Path(run_dir), device=device, weights_only=True
    )
    return model


def build_artificial(
    model_type: Literal["gru", "rnn"],
    hidden_size: int,
    input_dim: int,
    *,
    num_classes: int = 10,
) -> nn.Module:
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel

    if model_type == "gru":
        return BaselineGRUModel(input_dim, hidden_size, num_classes=num_classes)
    return BaselineRNNModel(input_dim, hidden_size, num_classes=num_classes)


def cortical_ledger_from_artifacts(
    artifacts_dir: Path | str,
    *,
    pixels_per_step: int,
    cell_type: str = "gru_bio",
) -> ParamLedger:
    """Ledger A/B from cortical topology only (no biological training run required)."""
    from nn_model_biological.common.task_model import PMNISTBioModel
    from nn_model_biological.config import BioCellConfig, BioModelConfig

    art = Path(artifacts_dir).expanduser().resolve()
    p = int(pixels_per_step)
    cfg = BioModelConfig(
        cell=BioCellConfig(cell_type=cell_type, artifacts_dir=art),  # type: ignore[arg-type]
        input_dim=p,
        pixels_per_step=p,
    )
    model = PMNISTBioModel.from_artifacts(art, cfg, device="cpu")
    return ledger_cortical(model)

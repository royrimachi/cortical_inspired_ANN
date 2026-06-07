"""Build cortical recurrent cells (GRU-gated vs Elman RNN-bio)."""

from __future__ import annotations

from dataclasses import replace
from typing import Union

import torch.nn as nn

from nn_model_biological.common.artifacts import V2Topology
from nn_model_biological.config import CellType, BioCellConfig
from nn_model_biological.rnn_bio.cell import CorticalElmanCell, RecurrenceMode
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

CorticalCell = Union[CorticallyGatedResidualGRUCell, CorticalElmanCell]


def build_cell(
    topo: V2Topology,
    cfg: BioCellConfig,
    *,
    device: str | torch.device | None = None,
) -> CorticalCell:
    """Instantiate cell from ``cfg.cell_type`` (default ``gru_bio``)."""
    ct: CellType = cfg.cell_type
    if ct == "gru_bio":
        return CorticallyGatedResidualGRUCell(topo, cfg, device=device)
    if ct == "gru_bio_no_dale_plastic":
        cfg_v = replace(cfg, enforce_plastic_dale=False, share_recurrent_stack_across_gates=False)
        return CorticallyGatedResidualGRUCell(topo, cfg_v, device=device)
    if ct == "gru_bio_shared_weff":
        cfg_v = replace(cfg, enforce_plastic_dale=True, share_recurrent_stack_across_gates=True)
        return CorticallyGatedResidualGRUCell(topo, cfg_v, device=device)
    if ct == "rnn_bio":
        return CorticalElmanCell(topo, cfg, recurrence_mode="pc", device=device)
    if ct == "rnn_bio_full":
        return CorticalElmanCell(topo, cfg, recurrence_mode="full", device=device)
    raise ValueError(f"unknown cell_type {ct!r}")

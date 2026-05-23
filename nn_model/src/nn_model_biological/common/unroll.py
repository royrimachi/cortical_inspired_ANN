"""Sequence unroll over CorticallyGatedResidualGRUCell."""

from __future__ import annotations

import torch

from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell


def unroll_cell(
    cell: CorticallyGatedResidualGRUCell,
    h0: torch.Tensor,
    drives: torch.Tensor | None = None,
    *,
    T: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``T`` steps; return ``(h_seq, h_final)`` with ``h_seq`` shape ``[B, T, H]``."""
    if h0.dim() != 2:
        raise ValueError("h0 must be (batch, H)")
    B, H = h0.shape
    if drives is None:
        if T is None:
            raise ValueError("T or drives required")
        drives = torch.zeros(B, T, H, device=h0.device, dtype=h0.dtype)
    else:
        if drives.dim() != 3 or drives.shape[0] != B or drives.shape[2] != H:
            raise ValueError("drives must be (batch, T, H)")
        T = drives.shape[1]

    hs = []
    h = h0
    for t in range(T):
        d_t = drives[:, t, :]
        h = cell(h, d_t)  # type: ignore[assignment]
        hs.append(h.unsqueeze(1))
    h_seq = torch.cat(hs, dim=1)
    return h_seq, h

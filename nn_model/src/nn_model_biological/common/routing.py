"""Thalamic input and laminar readout routing (Milestone 2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from nn_model_biological.common.bin_roles import ReadoutSlices


class ThalamicInputProjection(nn.Module):
    """Learnable ``W_in[H,D]`` with row mask restricting drive to thalamic target bins."""

    def __init__(
        self,
        H: int,
        input_dim: int,
        row_mask: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.H = int(H)
        self.input_dim = int(input_dim)
        mask = row_mask.view(-1).to(dtype=dtype).clone()
        dev = mask.device
        self.register_buffer("row_mask", mask)
        self.W_in = nn.Parameter(torch.empty(H, input_dim, dtype=dtype, device=dev))
        nn.init.xavier_uniform_(self.W_in)
        with torch.no_grad():
            self.W_in.mul_(self.row_mask.view(-1, 1))

    @torch.no_grad()
    def clamp_masked_weights(self) -> None:
        """Zero masked rows after optimizer step (AdamW weight decay hygiene)."""
        self.W_in.data.mul_(self.row_mask.view(-1, 1))

    def effective_W(self) -> torch.Tensor:
        return self.row_mask.view(-1, 1) * self.W_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``[B,D]`` or ``[B,T,D]`` → drive ``[B,H]`` or ``[B,T,H]`` via ``x @ W_eff.T``."""
        W_eff = self.effective_W()
        if x.dim() == 2:
            return x @ W_eff.T
        if x.dim() == 3:
            return x @ W_eff.T
        raise ValueError(f"x must be (B,D) or (B,T,D), got {tuple(x.shape)}")


class LaminarReadout(nn.Module):
    """Classifier on concatenated readout bin slices (static int bounds)."""

    def __init__(
        self,
        slices: ReadoutSlices,
        num_classes: int = 10,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self._r0_l23 = int(slices.r0_l23)
        self._r1_l23 = int(slices.r1_l23)
        self._r0_l5 = int(slices.r0_l5)
        self._r1_l5 = int(slices.r1_l5)
        self._ranges = (
            slices.ranges
            if slices.ranges
            else (
                (slices.r0_l23, slices.r1_l23),
                (slices.r0_l5, slices.r1_l5),
            )
        )
        self.d_ro = int(slices.d_ro)
        self.head = nn.Linear(self.d_ro, int(num_classes), dtype=dtype)

    def pool_hidden(self, h: torch.Tensor) -> torch.Tensor:
        parts = [h[:, r0:r1] for r0, r1 in self._ranges if r1 > r0]
        return torch.cat(parts, dim=1).contiguous()

    def forward_features(self, feat: torch.Tensor) -> torch.Tensor:
        """Logits from pooled readout features ``[B, D_ro]``."""
        return self.head(feat)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.pool_hidden(h))

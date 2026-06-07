"""Dense [H,H] gate weights: stitched W_bio + masked plasticity, single matmul forward.

Theoretical (column):  pre = W_eff @ h_col
GPU (batch row):       pre = h @ W_eff.T

Effective weights (structural mask on the **sum** prevents drift in dead entries):
    W_eff = M_dense * (W_bio + lambda * softplus(delta_theta) * Sigma_dense)

``M_dense`` multiplies the combined sum so inactive pathways stay zero at every step;
gradients on ``delta_theta`` at masked positions are zero because ``W_eff_ij`` is
constant w.r.t. ``delta_ij`` when ``M_dense_ij == 0``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseGateStack(nn.Module):
    """One recurrent gate stack (z, r, or h) as a dense masked bilinear map."""

    def __init__(
        self,
        W_bio: torch.Tensor,
        M_dense: torch.Tensor,
        Sigma_dense: torch.Tensor,
        fan_in_row_scale: torch.Tensor | None,
        *,
        lambda_: float = 1.0,
        enforce_plastic_dale: bool = True,
    ) -> None:
        super().__init__()
        if W_bio.shape != M_dense.shape or W_bio.shape != Sigma_dense.shape:
            raise ValueError("W_bio, M_dense, Sigma_dense must share shape [H,H]")
        H = int(W_bio.shape[0])
        self.H = H
        self.lambda_ = float(lambda_)
        self.enforce_plastic_dale = bool(enforce_plastic_dale)

        self.register_buffer("W_bio", W_bio.clone())
        self.register_buffer("M_dense", M_dense.clone())
        self.register_buffer("Sigma_dense", Sigma_dense.clone())
        if fan_in_row_scale is not None:
            self.register_buffer("fan_in_row_scale", fan_in_row_scale.clone())
        else:
            self.fan_in_row_scale = None

        self.delta_theta = nn.Parameter(
            torch.zeros(H, H, dtype=W_bio.dtype, device=W_bio.device)
        )

    def effective_W(self) -> torch.Tensor:
        """``M_dense * (W_bio + lambda * softplus(delta) * Sigma)`` — shape [H, H]."""
        plastic = self.lambda_ * F.softplus(self.delta_theta)
        if self.enforce_plastic_dale:
            plastic = plastic * self.Sigma_dense
        return self.M_dense * (self.W_bio + plastic)

    def project(
        self,
        h: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``h @ (W_eff * col_mask).T`` with optional per-target-row fan-in scale."""
        if h.dim() != 2 or h.shape[1] != self.H:
            raise ValueError(f"h must be (batch, {self.H}), got {tuple(h.shape)}")
        W_eff = self.effective_W()
        W_masked = W_eff * col_mask.view(1, -1)
        pre = h @ W_masked.T
        if self.fan_in_row_scale is not None:
            pre = pre * self.fan_in_row_scale.view(1, -1)
        return pre

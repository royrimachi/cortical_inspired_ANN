"""Masked residual plasticity: W_eff from frozen bio conductance + trainable delta on mask."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_model.challenges.permuted_mnist.model import build_pmnist_task_model
from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel
from nn_model.challenges.whisker_frequency.model import ReadoutPool
from nn_model.rnn import BioBlockSparseRNN


class MaskedResidualConductanceLinear(nn.Module):
    """Wrap ``BioSparseRecurrentLinear``: ``softplus(theta_bio + delta)`` with frozen ``theta_bio``."""

    def __init__(self, base_linear: nn.Module) -> None:
        super().__init__()
        self.base = base_linear
        self.deltas = nn.ParameterDict()
        self.register_buffer("_mask_st", base_linear.mask_st.clone())
        for key, theta in base_linear.blocks.items():
            self.register_buffer(f"theta_bio_{key}", theta.detach().clone())
            self.deltas[key] = nn.Parameter(torch.zeros_like(theta))
            theta.requires_grad = False

    @property
    def num_bins(self) -> int:
        return int(self.base.num_bins)

    @property
    def n_total(self) -> int:
        return int(self.base.n_total)

    def segment_slice(self, bin_index: int) -> tuple[int, int]:
        return self.base.segment_slice(bin_index)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 2 or h.shape[1] != self.n_total:
            raise ValueError(f"h must be (batch, {self.n_total})")
        z = torch.zeros_like(h)
        sigma_s = self.base.sigma_s
        inh_gain = self.base.inh_gain
        for s in range(self.num_bins):
            for t in range(self.num_bins):
                if not bool(self._mask_st[s, t].item()):
                    continue
                key = f"s_{s:02d}_t_{t:02d}"
                theta_bio = getattr(self, f"theta_bio_{key}")
                theta = theta_bio + self.deltas[key]
                w_eff = sigma_s[s] * F.softplus(theta)
                if float(sigma_s[s].item()) < 0.0:
                    w_eff = w_eff * inh_gain.to(dtype=w_eff.dtype, device=w_eff.device)
                s0, s1 = self.segment_slice(s)
                t0, t1 = self.segment_slice(t)
                z[:, t0:t1] = z[:, t0:t1] + h[:, s0:s1] @ w_eff
        for t in range(self.num_bins):
            t0, t1 = self.segment_slice(t)
            sc = self.base._fan_in_scale[t].to(dtype=z.dtype, device=z.device)
            z[:, t0:t1] = z[:, t0:t1] * sc
        return z


def attach_masked_residual(rnn: BioBlockSparseRNN) -> BioBlockSparseRNN:
    """Replace ``rnn.linear`` with masked-residual wrapper (in-place on module)."""
    rnn.linear = MaskedResidualConductanceLinear(rnn.linear)  # type: ignore[assignment]
    return rnn


def build_pmnist_masked_residual_model(
    csv_path: Path,
    *,
    weight_mode: Literal["conductance", "masked_residual"] = "conductance",
    **kwargs,
) -> PMNISTBioTaskModel:
    model = build_pmnist_task_model(csv_path, **kwargs)
    if weight_mode == "masked_residual":
        attach_masked_residual(model.rnn)
        print("PMNIST weight_mode=masked_residual (frozen theta_bio + trainable delta)")
    elif weight_mode != "conductance":
        raise ValueError(f"unknown weight_mode {weight_mode!r}")
    return model

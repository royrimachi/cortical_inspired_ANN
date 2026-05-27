"""Cortically constrained Elman (RNN-bio) — leaky residual Elman, no r/z gates.

| Class / mode | ``cell_type`` | Recurrence columns |
|--------------|---------------|--------------------|
| ``RNNBioPCCell`` / ``recurrence_mode="pc"`` | ``rnn_bio`` | PC laminar bins only |
| ``RNNBioFullCell`` / ``recurrence_mode="full"`` | ``rnn_bio_full`` | All columns allowed by ``M`` |
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

from nn_model_biological.common.leak import build_leak_alpha_per_unit
from nn_model.tau_config import resolve_tau_ms
from nn_model_biological.common.artifacts import V2Topology, load_v2_artifacts
from nn_model_biological.common.bin_roles import BinRoles, bin_roles_from_labels, column_mask_from_bins
from nn_model_biological.config import BioCellConfig
from nn_model_biological.common.dense_gates import DenseGateStack
from nn_model_biological.common.stitch import (
    build_fan_in_row_scale,
    build_sigma_dense,
    stitch_block_dict_to_dense,
)

RecurrenceMode = Literal["pc", "full"]


class CorticalElmanCell(nn.Module):
    """Leaky residual Elman on masked W_bio: tanh(pre + drive + b) with per-unit alpha."""

    def __init__(
        self,
        topo: V2Topology,
        cfg: BioCellConfig | None = None,
        *,
        recurrence_mode: RecurrenceMode = "pc",
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        cfg = cfg or BioCellConfig()
        dev = torch.device(device or "cpu")
        dtype = torch.float32 if cfg.dtype == "float32" else torch.float64
        mode: RecurrenceMode = recurrence_mode
        if mode not in ("pc", "full"):
            raise ValueError(f"recurrence_mode must be 'pc' or 'full', got {mode!r}")

        self.cfg = cfg
        self.recurrence_mode = mode
        self.H = topo.H
        self.src_labels = list(topo.src_labels)
        roles = bin_roles_from_labels(self.src_labels)

        offsets_t = torch.tensor(topo.offsets, device=dev, dtype=torch.long)
        n_per_bin_t = torch.tensor(topo.n_per_bin, device=dev, dtype=torch.long)
        self.register_buffer("offsets", offsets_t)
        self.register_buffer("n_per_bin", n_per_bin_t)

        W_bio, M_dense = stitch_block_dict_to_dense(
            topo.w_bio_blocks, topo.offsets, topo.M, topo.within_masks
        )
        W_bio = W_bio.to(device=dev, dtype=dtype)
        M_dense = M_dense.to(device=dev, dtype=dtype)
        Sigma = build_sigma_dense(topo.offsets, topo.dale_sign).to(device=dev, dtype=dtype)

        fan_in_scale = None
        if cfg.fan_in_normalize:
            fan_in_scale = build_fan_in_row_scale(
                M_dense.cpu(),
                topo.offsets,
                topo.n_per_bin,
                eps=cfg.fan_in_eps,
            ).to(device=dev, dtype=dtype)

        lam = float(cfg.lambda_rec if cfg.lambda_rec is not None else cfg.lambda_h)
        self.gates_rec = DenseGateStack(
            W_bio, M_dense, Sigma, fan_in_scale, lambda_=lam
        )

        self.register_buffer(
            "col_mask_pc",
            column_mask_from_bins(offsets_t, roles.pc_bins, H=topo.H, device=dev, dtype=dtype),
        )
        if mode == "full":
            col_rec = torch.ones(topo.H, device=dev, dtype=dtype)
        else:
            col_rec = self.col_mask_pc
        self.register_buffer("col_mask_rec", col_rec)

        bias_init = float(
            cfg.bias_rec_init if cfg.bias_rec_init is not None else cfg.bias_h_init
        )
        self.b_rec = nn.Parameter(
            torch.full((topo.H,), bias_init, device=dev, dtype=dtype)
        )

        tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
            tau_config=cfg.tau_config,
            tau_pc_ms=None,
            tau_pv_ms=None,
            tau_sst_ms=None,
            tau_vip_ms=None,
        )
        alpha = build_leak_alpha_per_unit(
            n_per_bin_t,
            self.src_labels,
            device=dev,
            dtype=dtype,
            leak_enabled=cfg.leak_enabled,
            dt_ms=cfg.dt_ms,
            tau_pc_ms=tau_pc,
            tau_pv_ms=tau_pv,
            tau_sst_ms=tau_sst,
            tau_vip_ms=tau_vip,
        )
        self.register_buffer("alpha", alpha)
        self.roles = roles

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | None = None,
        cfg: BioCellConfig | None = None,
        *,
        recurrence_mode: RecurrenceMode = "pc",
        device: torch.device | str | None = None,
    ) -> CorticalElmanCell:
        cfg = cfg or BioCellConfig()
        art = artifacts_dir or cfg.artifacts_dir
        topo = load_v2_artifacts(Path(art))
        return cls(topo, cfg, recurrence_mode=recurrence_mode, device=device)

    def forward(
        self,
        h: torch.Tensor,
        drive: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if h.dim() != 2 or h.shape[1] != self.H:
            raise ValueError(f"h must be (batch, {self.H})")

        pre = self.gates_rec.project(h, self.col_mask_rec)
        if drive is None:
            drive_term = 0.0
        else:
            if drive.shape != h.shape:
                raise ValueError("drive must match h shape [B, H]")
            drive_term = drive
        x = pre + drive_term + self.b_rec
        clip = self.cfg.pre_tanh_clip
        if clip is not None and clip > 0:
            x = torch.clamp(x, min=-float(clip), max=float(clip))
        h_tilde = torch.tanh(x)
        delta_h = h_tilde - h
        h_next = h + self.alpha.view(1, -1) * delta_h

        if return_aux:
            return h_next, {
                "pre_rec": pre,
                "h_tilde": h_tilde,
                "delta_h": delta_h,
            }
        return h_next


class RNNBioPCCell(CorticalElmanCell):
    """RNN-bio with PC-column recurrence only (``cell_type=rnn_bio``)."""

    def __init__(
        self,
        topo: V2Topology,
        cfg: BioCellConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(topo, cfg, recurrence_mode="pc", device=device)

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | None = None,
        cfg: BioCellConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> RNNBioPCCell:
        cfg = cfg or BioCellConfig(cell_type="rnn_bio")
        art = artifacts_dir or cfg.artifacts_dir
        topo = load_v2_artifacts(Path(art))
        return cls(topo, cfg, device=device)


class RNNBioFullCell(CorticalElmanCell):
    """RNN-bio with full ``W_eff`` fan-in (all ``M`` columns; ``cell_type=rnn_bio_full``)."""

    def __init__(
        self,
        topo: V2Topology,
        cfg: BioCellConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(topo, cfg, recurrence_mode="full", device=device)

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | None = None,
        cfg: BioCellConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> RNNBioFullCell:
        cfg = cfg or BioCellConfig(cell_type="rnn_bio_full")
        art = artifacts_dir or cfg.artifacts_dir
        topo = load_v2_artifacts(Path(art))
        return cls(topo, cfg, device=device)

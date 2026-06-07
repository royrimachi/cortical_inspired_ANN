"""Cortically-gated residual GRU cell (Model V2, Milestone 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


class CorticallyGatedResidualGRUCell(nn.Module):
    """Single-step cortical GRU with PV/SST/VIP/PC gate routing and residual leak."""

    def __init__(
        self,
        topo: V2Topology,
        cfg: BioCellConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        cfg = cfg or BioCellConfig()
        dev = torch.device(device or "cpu")
        dtype = torch.float32 if cfg.dtype == "float32" else torch.float64

        self.cfg = cfg
        self.H = topo.H
        self.share_recurrent_stack_across_gates = bool(cfg.share_recurrent_stack_across_gates)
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

        if self.share_recurrent_stack_across_gates:
            shared = DenseGateStack(
                W_bio,
                M_dense,
                Sigma,
                fan_in_scale,
                lambda_=cfg.lambda_rec,
                enforce_plastic_dale=cfg.enforce_plastic_dale,
            )
            # Keep historical attribute names for downstream tooling.
            self.gates_shared = shared
            self.gates_r = shared
            self.gates_z = shared
            self.gates_h = shared
        else:
            self.gates_r = DenseGateStack(
                W_bio,
                M_dense,
                Sigma,
                fan_in_scale,
                lambda_=cfg.lambda_r,
                enforce_plastic_dale=cfg.enforce_plastic_dale,
            )
            self.gates_z = DenseGateStack(
                W_bio.clone(),
                M_dense,
                Sigma,
                fan_in_scale,
                lambda_=cfg.lambda_z,
                enforce_plastic_dale=cfg.enforce_plastic_dale,
            )
            self.gates_h = DenseGateStack(
                W_bio.clone(),
                M_dense,
                Sigma,
                fan_in_scale,
                lambda_=cfg.lambda_h,
                enforce_plastic_dale=cfg.enforce_plastic_dale,
            )

        self.register_buffer(
            "col_mask_pv",
            column_mask_from_bins(offsets_t, roles.pv_bins, H=topo.H, device=dev, dtype=dtype),
        )
        self.register_buffer(
            "col_mask_sst",
            column_mask_from_bins(offsets_t, roles.sst_bins, H=topo.H, device=dev, dtype=dtype),
        )
        self.register_buffer(
            "col_mask_vip",
            column_mask_from_bins(offsets_t, roles.vip_bins, H=topo.H, device=dev, dtype=dtype),
        )
        self.register_buffer(
            "col_mask_pc",
            column_mask_from_bins(offsets_t, roles.pc_bins, H=topo.H, device=dev, dtype=dtype),
        )

        self.b_r = nn.Parameter(torch.full((topo.H,), cfg.bias_r_init, device=dev, dtype=dtype))
        self.b_z = nn.Parameter(torch.full((topo.H,), cfg.bias_z_init, device=dev, dtype=dtype))
        self.b_h = nn.Parameter(torch.full((topo.H,), cfg.bias_h_init, device=dev, dtype=dtype))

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
        device: torch.device | str | None = None,
    ) -> CorticallyGatedResidualGRUCell:
        cfg = cfg or BioCellConfig()
        art = artifacts_dir or cfg.artifacts_dir
        topo = load_v2_artifacts(Path(art))
        return cls(topo, cfg, device=device)

    def forward(
        self,
        h: torch.Tensor,
        drive: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """One timestep: ``h`` is ``h_prev`` shape ``[B, H]``; optional ``drive`` ``[B, H]``."""
        if h.dim() != 2 or h.shape[1] != self.H:
            raise ValueError(f"h must be (batch, {self.H})")

        stack_r = self.gates_r
        stack_z = self.gates_z
        stack_h = self.gates_h

        pre_r = stack_r.project(h, self.col_mask_pv)
        r = torch.sigmoid(pre_r + self.b_r)

        g_sst = stack_z.project(h, self.col_mask_sst)
        g_vip = stack_z.project(h, self.col_mask_vip)
        z = torch.sigmoid(g_sst - g_vip + self.b_z)

        h_masked = r * h
        pre_h = stack_h.project(h_masked, self.col_mask_pc)
        if drive is None:
            drive_term = 0.0
        else:
            if drive.shape != h.shape:
                raise ValueError("drive must match h shape [B, H]")
            drive_term = drive
        h_tilde = torch.tanh(pre_h + drive_term + self.b_h)

        delta_h = z * h_tilde - (1.0 - r) * h
        h_next = h + self.alpha.view(1, -1) * delta_h

        if return_aux:
            aux = {
                "r": r,
                "z": z,
                "h_tilde": h_tilde,
                "delta_h": delta_h,
                "pre_r": pre_r,
                "g_sst": g_sst,
                "g_vip": g_vip,
            }
            return h_next, aux
        return h_next

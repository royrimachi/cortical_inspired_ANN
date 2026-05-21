"""PMNIST V2 full column model: thalamus + cortical cell + laminar readout."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from nn_model.v2.artifacts import V2Topology, load_v2_artifacts
from nn_model.v2.bin_roles import (
    readout_slices_from_labels,
    row_mask_from_bins,
    thalamic_target_bin_indices,
)
from nn_model.v2.config import ReadoutPool, V2CellConfig, V2ModelConfig
from nn_model.v2.cortical_gru_cell import CorticallyGatedResidualGRUCell
from nn_model.v2.routing import LaminarReadout, ThalamicInputProjection


class PMNISTV2Model(nn.Module):
    """Sequence model: ``x_seq [B,T,D]`` → logits ``[B, num_classes]``."""

    def __init__(
        self,
        cell: CorticallyGatedResidualGRUCell,
        thalamus: ThalamicInputProjection,
        readout: LaminarReadout,
        *,
        readout_pool: ReadoutPool = "last",
        readout_tail_steps: int = 5,
    ) -> None:
        super().__init__()
        self.cell = cell
        self.thalamus = thalamus
        self.readout = readout
        self.readout_pool: ReadoutPool = readout_pool
        self.readout_tail_steps = int(readout_tail_steps)
        self.H = int(cell.H)
        self.input_dim = int(thalamus.input_dim)

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | None = None,
        model_cfg: V2ModelConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> PMNISTV2Model:
        model_cfg = model_cfg or V2ModelConfig()
        cell_cfg = model_cfg.cell
        if artifacts_dir is not None:
            cell_cfg = V2CellConfig(
                artifacts_dir=Path(artifacts_dir),
                lambda_r=cell_cfg.lambda_r,
                lambda_z=cell_cfg.lambda_z,
                lambda_h=cell_cfg.lambda_h,
                fan_in_normalize=cell_cfg.fan_in_normalize,
                fan_in_eps=cell_cfg.fan_in_eps,
                leak_enabled=cell_cfg.leak_enabled,
                dt_ms=cell_cfg.dt_ms,
                bias_r_init=cell_cfg.bias_r_init,
                bias_z_init=cell_cfg.bias_z_init,
                bias_h_init=cell_cfg.bias_h_init,
                dtype=cell_cfg.dtype,
            )
        topo = load_v2_artifacts(cell_cfg.artifacts_dir)
        dev = torch.device(device or "cpu")
        dtype = torch.float32 if cell_cfg.dtype == "float32" else torch.float64

        cell = CorticallyGatedResidualGRUCell(topo, cell_cfg, device=dev)
        thal_bins = thalamic_target_bin_indices(topo.src_labels)
        row_mask = row_mask_from_bins(
            cell.offsets,
            thal_bins,
            H=topo.H,
            device=dev,
            dtype=dtype,
        )
        thalamus = ThalamicInputProjection(
            topo.H,
            model_cfg.input_dim,
            row_mask,
            dtype=dtype,
        ).to(dev)
        ro_slices = readout_slices_from_labels(topo.offsets, topo.src_labels)
        readout = LaminarReadout(ro_slices, model_cfg.num_classes, dtype=dtype).to(dev)
        model = cls(
            cell,
            thalamus,
            readout,
            readout_pool=model_cfg.readout_pool,
            readout_tail_steps=model_cfg.readout_tail_steps,
        )
        return model.to(dev)

    def initial_state(
        self,
        batch: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        dt = dtype or next(self.parameters()).dtype
        return torch.zeros(batch, self.H, device=dev, dtype=dt)

    def forward(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_seq.dim() != 3:
            raise ValueError(f"x_seq must be (B,T,D), got {tuple(x_seq.shape)}")
        b, _t, d = x_seq.shape
        if d != self.input_dim:
            raise ValueError(f"input_dim {d} != model {self.input_dim}")

        drives = self.thalamus(x_seq)
        h = h0 if h0 is not None else self.initial_state(
            b, device=x_seq.device, dtype=x_seq.dtype
        )
        T = int(drives.shape[1])

        if self.readout_pool == "last":
            for t in range(T):
                h = self.cell(h, drives[:, t, :])
            return self.readout(h)

        pool_k = min(self.readout_tail_steps, T)
        t_start = T - pool_k
        acc: torch.Tensor | None = None
        count = 0
        for t in range(T):
            h = self.cell(h, drives[:, t, :])
            if t >= t_start:
                feat_t = self.readout.pool_hidden(h)
                acc = feat_t if acc is None else acc + feat_t
                count += 1
        if acc is None or count == 0:
            raise RuntimeError("mean_tail readout produced no tail features")
        return self.readout.forward_features(acc / float(count))

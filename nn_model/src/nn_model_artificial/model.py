"""Standard engineering GRU baseline for p-MNIST."""

from __future__ import annotations

import torch
import torch.nn as nn


class BaselineGRUModel(nn.Module):
    """x_seq [B,T,D] -> logits [B, C] via Linear -> GRU -> last-step readout."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.num_classes = int(num_classes)
        self.input_proj = nn.Linear(self.input_dim, self.hidden_size)
        self.core = nn.GRU(
            self.hidden_size,
            self.hidden_size,
            batch_first=True,
            num_layers=1,
        )
        self.readout = nn.Linear(self.hidden_size, self.num_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.dim() != 3:
            raise ValueError(f"x_seq must be (B,T,D), got {tuple(x_seq.shape)}")
        b, _t, d = x_seq.shape
        if d != self.input_dim:
            raise ValueError(f"input_dim {d} != model {self.input_dim}")
        x = self.input_proj(x_seq)
        out, _h = self.core(x)
        return self.readout(out[:, -1, :])


class BaselineRNNModel(nn.Module):
    """x_seq [B,T,D] -> logits [B, C] via Linear -> RNN -> last-step readout."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.num_classes = int(num_classes)
        self.input_proj = nn.Linear(self.input_dim, self.hidden_size)
        self.core = nn.RNN(
            self.hidden_size,
            self.hidden_size,
            batch_first=True,
            num_layers=1,
        )
        self.readout = nn.Linear(self.hidden_size, self.num_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.dim() != 3:
            raise ValueError(f"x_seq must be (B,T,D), got {tuple(x_seq.shape)}")
        b, _t, d = x_seq.shape
        if d != self.input_dim:
            raise ValueError(f"input_dim {d} != model {self.input_dim}")
        x = self.input_proj(x_seq)
        out, _h = self.core(x)
        return self.readout(out[:, -1, :])

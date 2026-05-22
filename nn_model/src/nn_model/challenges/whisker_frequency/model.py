"""Task model: RNN + linear readout on L5_PC with temporal pooling."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from nn_model.rnn import BioBlockSparseRNN

ReadoutPool = Literal["last", "mean_full", "mean_tail"]


def bin_index_for_label(labels: list[str], want: str) -> int:
    for i, lab in enumerate(labels):
        if lab == want:
            return i
    raise ValueError(f"label {want!r} not in {labels}")


class BioTaskModel(nn.Module):
    """Roll out ``BioBlockSparseRNN`` on ``u_{1:T}`` and classify from pooled L5_PC activity."""

    def __init__(
        self,
        rnn: BioBlockSparseRNN,
        *,
        num_classes: int = 2,
        input_scale: float = 1.0,
        readout_bin_label: str = "L5_PC",
        readout_pool: ReadoutPool = "mean_full",
        pool_ms: int = 50,
        dt_ms: float = 1.0,
    ) -> None:
        super().__init__()
        self.rnn = rnn
        self.num_classes = int(num_classes)
        self.input_scale = float(input_scale)
        self.readout_pool: ReadoutPool = readout_pool
        self.pool_ms = int(pool_ms)
        self.dt_ms = float(dt_ms)
        lin = rnn.linear
        labels = list(lin._src_labels)  # type: ignore[attr-defined]
        b = bin_index_for_label(labels, readout_bin_label)
        r0, r1 = lin.segment_slice(b)
        d = r1 - r0
        self._readout_r0 = int(r0)
        self._readout_r1 = int(r1)
        self.head = nn.Linear(d, self.num_classes)

    def _pool_steps(self, T: int) -> int:
        if self.readout_pool != "mean_tail":
            return T
        steps = max(1, int(round(self.pool_ms / self.dt_ms)))
        return min(steps, T)

    def initial_state(self, batch: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch, self.rnn.linear.n_total, device=device, dtype=dtype)

    def forward(self, u_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """``u_seq`` ``(B, T, input_dim)`` → logits ``(B, num_classes)`` from pooled L5_PC activity."""
        if self.input_scale != 1.0:
            u_seq = u_seq * self.input_scale
        b, T, _ = u_seq.shape
        if h0 is None:
            h = self.initial_state(b, device=u_seq.device, dtype=u_seq.dtype)
        else:
            h = h0

        if self.readout_pool == "last":
            for t in range(T):
                h = self.rnn(h, u_seq[:, t, :])
            h5 = h[:, self._readout_r0 : self._readout_r1]
            return self.head(h5)

        pool_k = self._pool_steps(T)
        t_start = T - pool_k if self.readout_pool == "mean_tail" else 0
        acc = None
        count = 0
        for t in range(T):
            h = self.rnn(h, u_seq[:, t, :])
            if t >= t_start:
                h5 = h[:, self._readout_r0 : self._readout_r1]
                acc = h5 if acc is None else acc + h5
                count += 1
        assert acc is not None and count > 0
        return self.head(acc / float(count))

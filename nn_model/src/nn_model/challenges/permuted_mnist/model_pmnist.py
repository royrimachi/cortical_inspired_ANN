"""p-MNIST task model: thalamic gain, last-step readout, zero baseline state."""

from __future__ import annotations

import torch
import torch.nn as nn

from nn_model.challenges.whisker_frequency.model import BioTaskModel, ReadoutPool, bin_index_for_label
from nn_model.rnn import BioBlockSparseRNN


class PMNISTBioTaskModel(BioTaskModel):
    """Sequential MNIST on bio RNN with learnable ``gamma_in`` and p-MNIST readout defaults."""

    def __init__(
        self,
        rnn: BioBlockSparseRNN,
        *,
        num_classes: int = 10,
        input_scale: float = 1.0,
        learnable_input_gain: bool = True,
        gamma_in_init: float | None = None,
        readout_bin_label: str = "L5_PC",
        readout_pool: ReadoutPool = "last",
        pool_ms: int = 50,
        dt_ms: float = 1.0,
    ) -> None:
        g_init = float(gamma_in_init if gamma_in_init is not None else input_scale)
        super().__init__(
            rnn,
            num_classes=num_classes,
            input_scale=1.0,
            readout_bin_label=readout_bin_label,
            readout_pool=readout_pool,
            pool_ms=pool_ms,
            dt_ms=dt_ms,
        )
        self.learnable_input_gain = bool(learnable_input_gain)
        self._fixed_input_scale = float(input_scale)
        if learnable_input_gain:
            self.gamma_in = nn.Parameter(
                torch.tensor(g_init, dtype=rnn.B_in.dtype, device=rnn.B_in.device)
            )
        else:
            self.register_buffer(
                "gamma_in",
                torch.tensor(g_init, dtype=rnn.B_in.dtype, device=rnn.B_in.device),
            )

    def effective_input_scale(self) -> torch.Tensor:
        if self.learnable_input_gain:
            return self.gamma_in
        return self.gamma_in

    def scale_inputs(self, u_seq: torch.Tensor) -> torch.Tensor:
        g = self.effective_input_scale().to(device=u_seq.device, dtype=u_seq.dtype)
        if g.dim() == 0:
            return u_seq * g
        return u_seq * g.view(1, 1, -1)

    def make_initial_state(
        self,
        batch: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        h0_std: float = 0.0,
    ) -> torch.Tensor:
        h = self.initial_state(batch, device=device, dtype=dtype)
        if float(h0_std) > 0.0:
            h = h + torch.randn_like(h) * float(h0_std)
        return h

    def forward(self, u_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        u_seq = self.scale_inputs(u_seq)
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


def init_thalamic_weights(rnn: BioBlockSparseRNN, *, scale: float = 0.1, seed: int | None = None) -> None:
    """Kaiming init for ``B_in`` / ``B_in_l5`` (non-zero sensory drive at start)."""
    if seed is not None:
        torch.manual_seed(int(seed))
    with torch.no_grad():
        nn.init.kaiming_uniform_(rnn.B_in, a=5**0.5)
        rnn.B_in.mul_(float(scale))
        if rnn.B_in_l5 is not None:
            nn.init.kaiming_uniform_(rnn.B_in_l5, a=5**0.5)
            rnn.B_in_l5.mul_(float(scale) * float(rnn.secondary_input_scale.item()))

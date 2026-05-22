"""Block-sparse recurrent linear map with Dale-constrained softplus weights."""
from __future__ import annotations

import logging
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_log = logging.getLogger("nn_model.bio_sparse")


class BioSparseRecurrentLinear(nn.Module):
    """``z_t = scale_t * sum_s M_{st} g_s sigma_s softplus(Theta^{(s to t)}) h^{(s)}`` in segment space.

    When ``fan_in_normalize`` is True, ``scale_t = 1/sqrt(max(fan_in_t, eps))`` with
    ``fan_in_t = sum_s M_{st} n_s`` (incoming presynaptic dimension count per target bin).

    For presynaptic inhibitory bins (``sigma_s < 0``), outgoing block weights are multiplied by
    ``inh_gain`` (default 1.0) after Dale sign, preserving sign while scaling inhibitory strength.

    Parameters are stored in ``nn.ParameterDict`` keyed by ``s_XX_t_YY`` for active mask entries.
    """

    def __init__(
        self,
        num_bins: int,
        n_per_bin: int | torch.Tensor,
        mask_st: torch.Tensor,
        sigma_s: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        verbose: bool = False,
        src_labels: Sequence[str] | None = None,
        tgt_labels: Sequence[str] | None = None,
        fan_in_normalize: bool = True,
        fan_in_eps: float = 1e-6,
        inh_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if device is None:
            dev = torch.device("cpu")
        else:
            dev = torch.device(device)

        self.num_bins = int(num_bins)
        self.verbose = bool(verbose)
        self._src_labels = list(src_labels) if src_labels is not None else [f"bin{s}" for s in range(self.num_bins)]
        self._tgt_labels = list(tgt_labels) if tgt_labels is not None else [f"bin{t}" for t in range(self.num_bins)]
        if len(self._src_labels) != self.num_bins or len(self._tgt_labels) != self.num_bins:
            raise ValueError("src_labels and tgt_labels must have length num_bins")

        if isinstance(n_per_bin, int):
            ns = torch.full((self.num_bins,), int(n_per_bin), dtype=torch.long, device=dev)
        else:
            ns = n_per_bin.to(device=dev, dtype=torch.long).view(-1)
            if ns.numel() != self.num_bins:
                raise ValueError("n_per_bin tensor must have shape (num_bins,)")

        self.register_buffer("_n_per_bin", ns)
        self.register_buffer("mask_st", mask_st.to(device=dev, dtype=torch.bool))
        self.register_buffer("sigma_s", sigma_s.to(device=dev, dtype=dtype))

        offs = torch.zeros(self.num_bins + 1, dtype=torch.long, device=dev)
        offs[1:] = torch.cumsum(self._n_per_bin, dim=0)
        self.register_buffer("_offsets", offs)
        self.n_total = int(offs[-1].item())

        # Per postsynaptic bin t: fan_in_t = sum_s M_st * n_s; scale recurrent drive into t.
        m_f = self.mask_st.to(dtype=torch.float32)
        ns_f = self._n_per_bin.to(dtype=torch.float32)
        fan_in = (m_f * ns_f.view(-1, 1)).sum(dim=0).clamp(min=float(fan_in_eps))
        if fan_in_normalize:
            scale = (1.0 / torch.sqrt(fan_in)).to(dtype=dtype)
        else:
            scale = torch.ones(self.num_bins, device=dev, dtype=dtype)
        self.register_buffer("_fan_in_scale", scale)
        ig = torch.tensor(float(inh_gain), device=dev, dtype=dtype)
        self.register_buffer("inh_gain", ig)

        self.blocks = nn.ParameterDict()
        for s in range(self.num_bins):
            for t in range(self.num_bins):
                if not bool(self.mask_st[s, t].item()):
                    continue
                ns_ = int(self._n_per_bin[s].item())
                nt_ = int(self._n_per_bin[t].item())
                key = f"s_{s:02d}_t_{t:02d}"
                self.blocks[key] = nn.Parameter(torch.zeros(ns_, nt_, device=dev, dtype=dtype))

        self._active_pairs: list[tuple[int, int, str]] = []
        for s in range(self.num_bins):
            for t in range(self.num_bins):
                if bool(self.mask_st[s, t].item()):
                    self._active_pairs.append((s, t, f"s_{s:02d}_t_{t:02d}"))

        if self.verbose:
            nblk = len(self._active_pairs)
            _log.info(
                "BioSparseRecurrentLinear built num_bins=%d n_total=%d active_blocks=%d device=%s dtype=%s",
                self.num_bins,
                self.n_total,
                nblk,
                dev,
                dtype,
            )

    def segment_slice(self, bin_index: int) -> tuple[int, int]:
        """Return ``start, end`` indices into the flat ``(n_total,)`` state for ``bin_index``."""
        i = int(bin_index)
        return int(self._offsets[i]), int(self._offsets[i + 1])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 2:
            raise ValueError("h must be (batch, n_total)")
        if h.shape[1] != self.n_total:
            raise ValueError(f"h.shape[1]={h.shape[1]} != n_total={self.n_total}")
        z = torch.zeros_like(h)
        pairs = getattr(self, "_active_pairs", None)
        if not pairs:
            pairs = [
                (s, t, f"s_{s:02d}_t_{t:02d}")
                for s in range(self.num_bins)
                for t in range(self.num_bins)
                if bool(self.mask_st[s, t].item())
            ]
        for s, t, key in pairs:
            t0, t1 = self.segment_slice(t)
            theta = self.blocks[key]
            w_eff = self.sigma_s[s] * F.softplus(theta)
            if float(self.sigma_s[s].item()) < 0.0:
                w_eff = w_eff * self.inh_gain.to(dtype=w_eff.dtype, device=w_eff.device)
            s0, s1 = self.segment_slice(s)
            h_s = h[:, s0:s1]
            z[:, t0:t1] = z[:, t0:t1] + h_s @ w_eff
            if self.verbose:
                _log.info(
                    "forward_block src=%s tgt=%s pathway=%d->%d shape=(%d,%d)",
                    self._src_labels[s],
                    self._tgt_labels[t],
                    s,
                    t,
                    h_s.shape[1],
                    w_eff.shape[1],
                )
        for t in range(self.num_bins):
            t0, t1 = self.segment_slice(t)
            sc = self._fan_in_scale[t].to(dtype=z.dtype, device=z.device)
            z[:, t0:t1] = z[:, t0:t1] * sc
        return z

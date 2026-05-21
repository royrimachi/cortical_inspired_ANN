"""Poisson spike-train stimuli for discrete-time thalamic input ``u``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StimulusConfig:
    """Low vs high Poisson rate classes (Hz)."""

    hz_class0: float = 20.0
    hz_class1: float = 40.0
    dt_ms: float = 1.0
    steps: int = 100
    amplitude: float = 1.0


class StimulusGenerator:
    """Bernoulli (discrete Poisson) spike trains per trial."""

    def __init__(self, cfg: StimulusConfig) -> None:
        self.cfg = cfg

    def _p_spike(self, rate_hz: float) -> float:
        dt_s = self.cfg.dt_ms * 1e-3
        p = float(rate_hz) * dt_s
        return min(max(p, 0.0), 1.0)

    def sample_trial(
        self,
        rng: torch.Generator,
        *,
        label: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return ``u`` shaped ``(T, 1)`` thalamic drive for one trial."""
        T = int(self.cfg.steps)
        rate = self.cfg.hz_class0 if int(label) == 0 else self.cfg.hz_class1
        p = self._p_spike(rate)
        u = torch.zeros(T, 1, device=device, dtype=dtype)
        draw = torch.rand(T, 1, device=device, dtype=dtype, generator=rng)
        u[draw < p] = float(self.cfg.amplitude)
        return u

    def sample_batch(
        self,
        labels: torch.Tensor,
        base_seed: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """``labels`` shape ``(B,)`` int64; returns ``u`` ``(B, T, 1)``."""
        B = int(labels.shape[0])
        T = int(self.cfg.steps)
        out = torch.empty(B, T, 1, device=device, dtype=dtype)
        for b in range(B):
            g = torch.Generator(device=device)
            g.manual_seed(int(base_seed) + b * 100_003 + int(labels[b].item()))
            out[b] = self.sample_trial(g, label=int(labels[b].item()), device=device, dtype=dtype)
        return out


def psychometric_pair_rates(f_mid_hz: float, delta_hz: float) -> tuple[float, float]:
    """Symmetric two-tone protocol: class0 below mid, class1 above by ``delta_hz/2``."""
    d = float(delta_hz) * 0.5
    return max(0.0, f_mid_hz - d), f_mid_hz + d

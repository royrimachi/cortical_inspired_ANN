"""Train- and eval-time input transforms for p-MNIST sequences.

Cache tensors are ``(B, T, D)`` float32 in ``[0, 1]``. Gaussian noise is clipped
back to ``[0, 1]`` after addition. Packet silence zeros entire timestep rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "TrainAugmentSpec",
    "apply_gaussian_noise",
    "apply_packet_silence",
    "apply_train_augment",
    "build_train_augment",
    "train_augment_from_dict",
]


@dataclass(frozen=True)
class TrainAugmentSpec:
    noise_sigma: float = 0.0
    packet_drop_frac: float = 0.0

    def is_active(self) -> bool:
        return self.noise_sigma > 0.0 or self.packet_drop_frac > 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "noise_sigma": float(self.noise_sigma),
            "packet_drop_frac": float(self.packet_drop_frac),
        }


def apply_gaussian_noise(u: torch.Tensor, sigma: float) -> torch.Tensor:
    """Additive Gaussian noise; clip to [0, 1] for normalized pixel inputs."""
    if sigma <= 0:
        return u
    out = u + torch.randn_like(u) * float(sigma)
    return out.clamp(0.0, 1.0)


def apply_packet_silence(
    u: torch.Tensor,
    frac: float,
    *,
    pixels_per_step: int,
) -> torch.Tensor:
    """Zero random timestep chunks (each step is D=pixels_per_step)."""
    if frac <= 0:
        return u
    b, t, d = u.shape
    if d != pixels_per_step:
        raise ValueError(f"expected D={pixels_per_step}, got {d}")
    n_drop = max(1, int(t * frac))
    out = u.clone()
    for bi in range(b):
        idx = torch.randperm(t, device=u.device)[:n_drop]
        out[bi, idx, :] = 0.0
    return out


def apply_train_augment(
    u: torch.Tensor,
    spec: TrainAugmentSpec,
    *,
    pixels_per_step: int,
) -> torch.Tensor:
    out = u
    if spec.noise_sigma > 0:
        out = apply_gaussian_noise(out, spec.noise_sigma)
    if spec.packet_drop_frac > 0:
        out = apply_packet_silence(
            out, spec.packet_drop_frac, pixels_per_step=pixels_per_step
        )
    return out


def build_train_augment(
    spec: TrainAugmentSpec | None,
    *,
    pixels_per_step: int,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    if spec is None or not spec.is_active():
        return None
    p = int(pixels_per_step)

    def _transform(u: torch.Tensor) -> torch.Tensor:
        return apply_train_augment(u, spec, pixels_per_step=p)

    return _transform


def train_augment_from_dict(raw: dict[str, Any] | None) -> TrainAugmentSpec | None:
    if not raw:
        return None
    spec = TrainAugmentSpec(
        noise_sigma=float(raw.get("noise_sigma", 0.0)),
        packet_drop_frac=float(raw.get("packet_drop_frac", 0.0)),
    )
    return spec if spec.is_active() else None


# Backward-compatible alias used in stress scripts.
apply_chunk_dropout = apply_packet_silence

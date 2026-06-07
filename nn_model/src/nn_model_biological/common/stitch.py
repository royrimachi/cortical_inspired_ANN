"""Stitch block-sparse W_bio into dense [H, H] (init only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def stitch_block_dict_to_dense(
    w_bio_blocks: dict[str, torch.Tensor],
    offsets: np.ndarray,
    M_bin: np.ndarray,
    within_masks: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``W_bio[H,H]`` and ``M_dense[H,H]`` (rows=target, cols=source)."""
    H = int(offsets[-1])
    W = torch.zeros(H, H, dtype=torch.float32)
    M_dense = torch.zeros(H, H, dtype=torch.float32)
    B = int(M_bin.shape[0])

    keys = sorted(w_bio_blocks.keys())
    if not keys:
        for s in range(B):
            s0, s1 = int(offsets[s]), int(offsets[s + 1])
            for t in range(B):
                if not bool(M_bin[s, t]):
                    continue
                keys.append(f"s_{s:02d}_t_{t:02d}")

    for key in keys:
        s, t = int(key.split("_")[1]), int(key.split("_")[3])
        if s >= B or t >= B:
            raise KeyError(f"invalid block key {key}")
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        if key not in w_bio_blocks:
            raise KeyError(f"missing block {key}")
        block = w_bio_blocks[key].float()
        t0, t1 = int(offsets[t]), int(offsets[t + 1])
        if block.shape != (t1 - t0, s1 - s0):
            raise ValueError(
                f"{key} shape {tuple(block.shape)} != ({t1 - t0}, {s1 - s0})"
            )
        W[t0:t1, s0:s1] = block
        if within_masks is not None and key in within_masks:
            within = within_masks[key].float()
            if within.shape != block.shape:
                raise ValueError(
                    f"{key} within-mask shape {tuple(within.shape)} != {tuple(block.shape)}"
                )
            M_dense[t0:t1, s0:s1] = within
        else:
            M_dense[t0:t1, s0:s1] = 1.0

    return W, M_dense


def build_sigma_dense(
    offsets: np.ndarray,
    dale_sign_per_bin: np.ndarray,
) -> torch.Tensor:
    """``Sigma[i,j] = dale_sign[src_bin(j)]`` for plasticity Dale on columns."""
    H = int(offsets[-1])
    B = len(dale_sign_per_bin)
    sigma = torch.zeros(H, H, dtype=torch.float32)
    for s in range(B):
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        sign = float(dale_sign_per_bin[s])
        sigma[:, s0:s1] = sign
    return sigma


def build_fan_in_row_scale(
    M_dense: torch.Tensor,
    offsets: np.ndarray,
    n_per_bin: np.ndarray,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per target unit row scale ``1/sqrt(fan_in)`` matching V1 bin fan-in rule."""
    H = int(offsets[-1])
    B = len(n_per_bin)
    M_bin = torch.zeros(B, B)
    for s in range(B):
        for t in range(B):
            t0, t1 = int(offsets[t]), int(offsets[t + 1])
            s0, s1 = int(offsets[s]), int(offsets[s + 1])
            if M_dense[t0:t1, s0:s1].any():
                M_bin[t, s] = 1.0
    fan_in_bin = (M_bin * torch.tensor(n_per_bin, dtype=torch.float32).view(1, -1)).sum(
        dim=1
    )
    scale = torch.ones(H, dtype=torch.float32)
    for t in range(B):
        t0, t1 = int(offsets[t]), int(offsets[t + 1])
        fi = float(fan_in_bin[t].item())
        sc = 1.0 / (fi**0.5) if fi > eps else 1.0
        scale[t0:t1] = sc
    return scale


def block_dict_reference_matmul(
    h: torch.Tensor,
    w_bio_blocks: dict[str, torch.Tensor],
    offsets: np.ndarray,
    M_bin: np.ndarray,
    *,
    source_bins: set[int] | None = None,
) -> torch.Tensor:
    """Reference block-loop projection (tests only)."""
    if h.dim() != 2:
        raise ValueError("h must be (batch, H)")
    B = int(M_bin.shape[0])
    z = torch.zeros_like(h)
    for s in range(B):
        if source_bins is not None and s not in source_bins:
            continue
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        h_s = h[:, s0:s1]
        for t in range(B):
            if not bool(M_bin[s, t]):
                continue
            key = f"s_{s:02d}_t_{t:02d}"
            W = w_bio_blocks[key]
            t0, t1 = int(offsets[t]), int(offsets[t + 1])
            z[:, t0:t1] = z[:, t0:t1] + h_s @ W.T
    return z

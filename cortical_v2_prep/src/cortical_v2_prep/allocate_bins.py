"""Proportional bin-width allocation with floor (V2 policy)."""

from __future__ import annotations

import numpy as np


def allocate_n_per_bin(
    N_raw: np.ndarray,
    *,
    H_ceiling: int,
    n_floor: int,
) -> np.ndarray:
    """Return length-B integer vector summing exactly to H_ceiling."""
    B = int(N_raw.shape[0])
    n_floor = int(n_floor)
    H_ceiling = int(H_ceiling)
    if H_ceiling < B * n_floor:
        raise ValueError(f"H_ceiling={H_ceiling} < 16*n_floor={B * n_floor}")

    H_rem = H_ceiling - B * n_floor
    total_raw = float(N_raw.sum())
    if total_raw <= 0:
        raise ValueError("N_raw sum must be positive")

    frac = N_raw.astype(np.float64) / total_raw
    floats = n_floor + H_rem * frac
    n = np.floor(floats).astype(np.int64)
    remainder = int(H_ceiling - int(n.sum()))
    if remainder > 0:
        fractional = floats - np.floor(floats)
        order = np.argsort(-fractional, kind="stable")
        for i in range(remainder):
            n[order[i % B]] += 1
    elif remainder < 0:
        order = np.argsort(floats - np.floor(floats), kind="mergesort")
        for i in range(-remainder):
            idx = order[i % B]
            if n[idx] > n_floor:
                n[idx] -= 1

    if int(n.sum()) != H_ceiling:
        raise RuntimeError(f"allocation failed: sum={n.sum()} != H={H_ceiling}")
    return n


def offsets_from_n_per_bin(n_per_bin: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(n_per_bin, dtype=np.int64)])

"""Population mask and Dale-type signs from bin index (presynaptic)."""
from __future__ import annotations

import numpy as np


def dale_sign_per_src_bin() -> np.ndarray:
    """Shape (16,), +1 for PC sources (bins 0,4,8,12), -1 for PV/SST/VIP."""
    s = np.arange(16, dtype=np.int64)
    is_pc = (s % 4) == 0
    out = np.where(is_pc, 1.0, -1.0).astype(np.float64)
    return out


def block_mask_from_p_density(
    p_density: np.ndarray,
    tau: float = 0.0,
) -> np.ndarray:
    """Binary mask M_st = 1[P_density > tau], shape (16, 16)."""
    return (p_density > tau).astype(np.float64)

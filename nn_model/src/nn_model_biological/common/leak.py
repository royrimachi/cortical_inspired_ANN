"""Per-unit leak alpha for biological cortical cells."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from nn_model.topology import cell_class_from_bin_label


def build_leak_alpha_per_unit(
    n_per_bin: torch.Tensor,
    src_labels: Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype,
    leak_enabled: bool,
    dt_ms: float = 1.0,
    tau_pc_ms: float = 20.0,
    tau_pv_ms: float = 10.0,
    tau_sst_ms: float = 15.0,
    tau_vip_ms: float = 15.0,
    leak_alpha_per_bin: Sequence[float] | None = None,
) -> torch.Tensor:
    """Per-unit leak ``α`` in ``(0, 1]`` for ``h' = (1-α)h + α·act(pre)``.

    If ``leak_enabled`` is False, returns all ones (recovers the legacy update ``h' = act(pre)``).

    If ``leak_alpha_per_bin`` is set (length ``num_bins``), each entry is used as ``α_b`` (clamped to
    ``[0, 1]``), ignoring class-based ``tau_*``. Otherwise ``α_b = min(dt_ms / τ_class, 1)``.
    """
    ns = n_per_bin.to(device=device, dtype=torch.long).view(-1)
    n_tot = int(ns.sum().item())
    if not leak_enabled:
        return torch.ones(n_tot, device=device, dtype=dtype)

    if float(dt_ms) <= 0.0:
        raise ValueError("dt_ms must be > 0 when leak_enabled")

    labels = list(src_labels)
    B = len(labels)
    if int(ns.numel()) != B:
        raise ValueError("n_per_bin length must match len(src_labels)")

    bin_alphas: list[float] = []
    if leak_alpha_per_bin is not None:
        if len(leak_alpha_per_bin) != B:
            raise ValueError(f"leak_alpha_per_bin length {len(leak_alpha_per_bin)} != num_bins {B}")
        for x in leak_alpha_per_bin:
            bin_alphas.append(float(min(max(float(x), 0.0), 1.0)))
    else:
        dtm = float(dt_ms)
        for b in range(B):
            cls = cell_class_from_bin_label(labels[b])
            if cls == "PC":
                taum = float(tau_pc_ms)
            elif cls == "PV":
                taum = float(tau_pv_ms)
            elif cls == "SST":
                taum = float(tau_sst_ms)
            elif cls == "VIP":
                taum = float(tau_vip_ms)
            else:
                taum = float(tau_pv_ms)
            if taum <= 0.0 or not np.isfinite(taum):
                ab = 1.0
            else:
                ab = min(dtm / taum, 1.0)
            bin_alphas.append(ab)

    parts: list[torch.Tensor] = []
    for b in range(B):
        nb = int(ns[b].item())
        ab = bin_alphas[b]
        parts.append(torch.full((nb,), ab, device=device, dtype=dtype))
    out = torch.cat(parts, dim=0)
    if out.numel() != n_tot:
        raise RuntimeError("internal: leak alpha size mismatch")
    return out

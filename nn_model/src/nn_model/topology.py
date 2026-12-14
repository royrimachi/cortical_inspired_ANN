"""Population mask and Dale-type signs from blueprint ``src_label`` strings."""

from __future__ import annotations

import numpy as np


def dale_sign_from_label(label: str) -> float:
    """Presynaptic Dale sign: +1 for excitatory principal (``*_PC``), -1 otherwise.

    Uses ``label.endswith('_PC')`` (strict suffix) rather than substring ``'_PC'``
    to reduce false positives. Non-``*_PC`` excitatory bins require future
    ``synapse_class`` / allowlist support in extraction.
    """
    s = str(label).strip()
    return 1.0 if s.endswith("_PC") else -1.0


def dale_sign_from_src_labels(labels: list[str]) -> np.ndarray:
    """Shape ``(len(labels),)``, float +1 / -1 per presynaptic bin label order."""
    return np.array([dale_sign_from_label(L) for L in labels], dtype=np.float64)


def cell_class_from_bin_label(label: str) -> str:
    """Return the cell-class token after the first underscore (e.g. ``L4_PC`` → ``PC``)."""
    s = str(label).strip()
    if "_" not in s:
        return "PC"
    return s.split("_", 1)[1]


def block_mask_from_p_density(
    p_density: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Boolean mask ``M_st = (P_density(s,t) > tau)``."""
    return (p_density > tau).astype(bool)


def block_mask_topk_per_row(
    p_density: np.ndarray,
    k: int,
    *,
    also_apply_tau: float | None = None,
    protect_diag: bool = False,
) -> np.ndarray:
    """For each presynaptic row ``s``, keep up to ``k`` targets with largest ``P_density``.

    If ``also_apply_tau`` is set, only entries with ``P_density > also_apply_tau`` are
    eligible; among those, take the top ``k`` by value (fewer than ``k`` if not enough
    pass the threshold).

    If ``protect_diag``, ``M[s,s]`` is forced True for all ``s`` in range.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    B = p_density.shape[0]
    mask = np.zeros((B, B), dtype=bool)
    thr = -np.inf if also_apply_tau is None else float(also_apply_tau)
    for s in range(B):
        row = np.asarray(p_density[s, :], dtype=np.float64)
        eligible = np.where(row > thr)[0]
        if eligible.size == 0:
            continue
        sub = row[eligible]
        top_local = eligible[np.argsort(-sub)[: min(k, eligible.size)]]
        mask[s, top_local] = True
    if protect_diag:
        i = np.arange(B)
        mask[i, i] = True
    return mask

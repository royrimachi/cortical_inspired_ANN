"""Conductance-style initialization for Dale–softplus block parameters."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    import numpy as np

SIGMA_DIST_EPS_UM = 1e-6
N_SYNA_MIN = 1.0
SIGMA_WEIGHT_FALLBACK = 0.1


def inverse_softplus(m: torch.Tensor, *, m_min: float = 1e-6) -> torch.Tensor:
    """Inverse of softplus: ``theta`` such that ``softplus(theta) == m`` (approximately).

    Exact inverse for ``m > 0`` is ``log(expm1(m))``. Values below ``m_min`` are clamped
    before inversion for numerical stability.
    """
    m_eff = torch.clamp(m, min=float(m_min))
    return torch.log(torch.expm1(m_eff))


def _distance_scale_factor(
    mu_d: float,
    sigma_d: float,
    spatial_lambda: float | None,
    *,
    use_pathwise: bool,
) -> float:
    """Return multiplicative decay in ``(0, 1]`` from blueprint distances.

    If ``use_pathwise`` is True: Gaussian on ``mu_dist`` / ``sigma_dist`` when ``sigma_dist`` is
    valid, else fall back to ``exp(-mu_dist / spatial_lambda)``.

    If ``use_pathwise`` is False (legacy): only ``exp(-mu_dist / spatial_lambda)`` when lambda is set.
    """
    if use_pathwise:
        if math.isfinite(mu_d) and math.isfinite(sigma_d) and sigma_d > SIGMA_DIST_EPS_UM:
            return float(math.exp(-0.5 * (mu_d / sigma_d) ** 2))
        if spatial_lambda is not None and float(spatial_lambda) > 0.0 and math.isfinite(mu_d):
            return float(math.exp(-mu_d / float(spatial_lambda)))
        return 1.0
    if spatial_lambda is not None and float(spatial_lambda) > 0.0 and math.isfinite(mu_d):
        return float(math.exp(-mu_d / float(spatial_lambda)))
    return 1.0


def initialize_block_parameters_conductance(
    params: nn.ParameterDict,
    *,
    mu_weight: "np.ndarray",
    sigma_weight: "np.ndarray",
    mask: "np.ndarray",
    mu_dist: "np.ndarray | None" = None,
    sigma_dist: "np.ndarray | None" = None,
    n_synapses: "np.ndarray | None" = None,
    spatial_lambda: float | None = None,
    use_blueprint_multiplicity: bool = True,
    use_blueprint_pathwise_distance: bool = True,
    synapse_mult_cap: float | None = None,
    mass_min: float = 1e-4,
    m_inv_min: float = 1e-6,
) -> None:
    """In-place init: for each ``(s,t)`` key ``s_XX_t_YY``, sample positive mass then ``inverse_softplus``.

    **Order:** sample ``m ~ mu_weight + sigma_weight * N(0,1)``, clamp; apply **distance** factor
    (pathwise Gaussian on ``mu_dist`` / ``sigma_dist``, else legacy ``exp(-mu_dist / spatial_lambda)``);
    multiply by ``sqrt(max(min(n_synapses, synapse_mult_cap), n_min))`` when multiplicity is enabled
    and ``synapse_mult_cap`` is set and positive; otherwise ``sqrt(max(n_synapses, n_min))``; clamp;
    ``inverse_softplus``.

    - ``sigma_weight``: per-pathway std; non-finite entries use ``SIGMA_WEIGHT_FALLBACK``.
    - ``use_blueprint_pathwise_distance=False`` and no multiplicity reproduces Phase-2-style init
      when ``spatial_lambda`` is also unset (no distance term).
    """
    import numpy as np

    device = next(iter(params.values())).device
    dtype = next(iter(params.values())).dtype
    mask_a = np.asarray(mask)

    for name, P in params.items():
        parts = name.split("_")
        if len(parts) != 4 or parts[0] != "s" or parts[2] != "t":
            continue
        s, t = int(parts[1]), int(parts[3])
        if not bool(mask_a[s, t]):
            continue
        mu = float(mu_weight[s, t])
        sig = float(sigma_weight[s, t])
        if not math.isfinite(mu):
            mu = 0.5
        if not math.isfinite(sig):
            sig = SIGMA_WEIGHT_FALLBACK
        noise = torch.randn(P.shape, device=device, dtype=dtype)
        m = mu + float(sig) * noise
        m = torch.clamp(m, min=float(mass_min))

        mu_d = float(np.asarray(mu_dist)[s, t]) if mu_dist is not None else float("nan")
        sig_d = float(np.asarray(sigma_dist)[s, t]) if sigma_dist is not None else float("nan")
        k = _distance_scale_factor(mu_d, sig_d, spatial_lambda, use_pathwise=use_blueprint_pathwise_distance)
        m = m * float(k)
        m = torch.clamp(m, min=float(mass_min))

        if use_blueprint_multiplicity and n_synapses is not None:
            ns = float(np.asarray(n_synapses)[s, t])
            if not math.isfinite(ns) or ns < N_SYNA_MIN:
                ns = N_SYNA_MIN
            if synapse_mult_cap is not None and float(synapse_mult_cap) > 0.0:
                ns = min(ns, float(synapse_mult_cap))
            m = m * math.sqrt(ns)
            m = torch.clamp(m, min=float(mass_min))

        with torch.no_grad():
            P.copy_(inverse_softplus(m, m_min=m_inv_min))

"""Frozen W_bio block initialization (magnitude sample + Dale sign once)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

SIGMA_WEIGHT_FALLBACK = 0.5
N_SYNA_MIN = 1.0


def audit_csv_weights(mu_weight: np.ndarray) -> dict[str, Any]:
    finite = mu_weight[np.isfinite(mu_weight)]
    if finite.size == 0:
        raise ValueError("no finite mu_weight in blueprint")
    mn = float(finite.min())
    mx = float(finite.max())
    convention = "magnitude" if mn >= -1e-12 else "signed"
    return {
        "csv_mu_weight_min": mn,
        "csv_mu_weight_max": mx,
        "csv_mu_sign_convention": convention,
    }


def _distance_scale(
    mu_d: float,
    sig_d: float,
    spatial_lambda: float | None,
    use_pathwise: bool,
) -> float:
    if not math.isfinite(mu_d):
        return 1.0
    if use_pathwise and math.isfinite(sig_d) and sig_d > 0:
        return float(np.exp(-(mu_d**2) / (2.0 * sig_d**2)))
    if spatial_lambda is not None and spatial_lambda > 0:
        return float(np.exp(-mu_d / spatial_lambda))
    return 1.0


def init_w_bio_blocks(
    matrices: dict[str, Any],
    mask: np.ndarray,
    n_per_bin: np.ndarray,
    dale_sign: np.ndarray,
    *,
    seed: int,
    mass_min: float,
    use_distance_scaling: bool,
    use_synapse_multiplicity: bool,
    synapse_mult_cap: float,
    spatial_lambda: float,
) -> dict[str, torch.Tensor]:
    """Build pre-signed W_bio blocks keyed s_SS_t_TT with shape (n_tgt, n_src)."""
    rng = np.random.default_rng(int(seed))
    B = int(matrices["num_bins"])
    mu_w = matrices["mu_weight"]
    sig_w = matrices["sigma_weight"]
    mu_d = matrices["mu_dist"]
    sig_d = matrices["sigma_dist"]
    n_syn = matrices["n_synapses"]
    blocks: dict[str, torch.Tensor] = {}
    sign_failures = 0

    for s in range(B):
        for t in range(B):
            if not bool(mask[s, t]):
                continue
            ns = int(n_per_bin[s])
            nt = int(n_per_bin[t])
            key = f"s_{s:02d}_t_{t:02d}"

            mu = float(mu_w[s, t])
            sig = float(sig_w[s, t])
            if not math.isfinite(mu):
                mu = 0.5
            if not math.isfinite(sig):
                sig = SIGMA_WEIGHT_FALLBACK

            mag = mu + sig * rng.standard_normal((nt, ns))
            mag = np.abs(mag)
            mag = np.maximum(mag, float(mass_min))

            if use_distance_scaling:
                k = _distance_scale(
                    float(mu_d[s, t]),
                    float(sig_d[s, t]),
                    float(spatial_lambda) if spatial_lambda > 0 else None,
                    use_pathwise=True,
                )
                mag = mag * k
                mag = np.maximum(mag, float(mass_min))

            if use_synapse_multiplicity:
                nsyn = float(n_syn[s, t])
                if not math.isfinite(nsyn) or nsyn < N_SYNA_MIN:
                    nsyn = N_SYNA_MIN
                if synapse_mult_cap > 0:
                    nsyn = min(nsyn, float(synapse_mult_cap))
                mag = mag * math.sqrt(nsyn)
                mag = np.maximum(mag, float(mass_min))

            sigma_s = float(dale_sign[s])
            W = (sigma_s * mag).astype(np.float32)
            blocks[key] = torch.from_numpy(W)

            mean_sign = float(np.sign(W.mean()))
            if sigma_s > 0 and mean_sign < 0.1:
                sign_failures += 1
            if sigma_s < 0 and mean_sign > -0.1:
                sign_failures += 1

    if sign_failures > 0:
        raise ValueError(f"W_bio sign audit failed on {sign_failures} blocks")

    return blocks


def sign_audit_report(blocks: dict[str, torch.Tensor], dale_sign: np.ndarray) -> list[str]:
    lines: list[str] = []
    for key, W in blocks.items():
        parts = key.split("_")
        s = int(parts[1])
        sigma_s = float(dale_sign[s])
        frac_pos = float((W > 0).float().mean().item())
        lines.append(f"{key} src_sign={sigma_s:+.0f} frac_positive={frac_pos:.3f}")
    return lines

"""Load blueprint CSV into dense bin×bin tensors and per-bin labels."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nn_model.config import default_blueprint_path

MAX_BINS = 64


def load_blueprint_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    path = default_blueprint_path() if csv_path is None else Path(csv_path)
    return pd.read_csv(path, na_values=["", "NA", "nan"])


def infer_num_bins(df: pd.DataFrame) -> int:
    """Infer grid size from max bin index (0-based)."""
    nb = int(max(df["src_bin"].max(), df["tgt_bin"].max())) + 1
    if nb > MAX_BINS:
        raise ValueError(f"num_bins={nb} exceeds MAX_BINS={MAX_BINS}")
    if nb < 1:
        raise ValueError("empty or invalid bin indices")
    return nb


def src_labels_per_bin(df: pd.DataFrame, num_bins: int) -> list[str]:
    """One representative ``src_label`` per presynaptic bin (order 0 .. num_bins-1)."""
    out: list[str] = []
    for b in range(num_bins):
        sub = df.loc[df["src_bin"] == b, "src_label"]
        if len(sub) == 0:
            raise ValueError(f"No blueprint row with src_bin={b}")
        out.append(str(sub.iloc[0]))
    return out


def tgt_labels_per_bin(df: pd.DataFrame, num_bins: int) -> list[str]:
    """One representative ``tgt_label`` per postsynaptic bin."""
    out: list[str] = []
    for b in range(num_bins):
        sub = df.loc[df["tgt_bin"] == b, "tgt_label"]
        if len(sub) == 0:
            raise ValueError(f"No blueprint row with tgt_bin={b}")
        out.append(str(sub.iloc[0]))
    return out


def load_blueprint_matrices(
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Read blueprint CSV and return dense ``num_bins × num_bins`` arrays.

    Keys:
      p_density, mu_weight, sigma_weight, mu_dist, sigma_dist, n_synapses,
      n_src, n_tgt (dense ``B×B``), num_bins (int), src_labels, tgt_labels (lists of str).

    Missing CSV columns ``n_src`` / ``n_tgt`` / ``sigma_dist`` yield all-``nan`` matrices.
    Missing ``(s,t)`` pairs are filled with ``0.0`` for ``p_density`` / ``n_synapses``,
    and ``nan`` for weight / distance fields unless a row exists.

    Duplicate ``(src_bin, tgt_bin)`` rows: the last occurrence in file order wins when filling
    the dense matrices (pandas row order preserved in ``fill_float`` indexing).
    """
    df = load_blueprint_dataframe(csv_path)
    B = infer_num_bins(df)
    s_idx = df["src_bin"].to_numpy(np.int64)
    t_idx = df["tgt_bin"].to_numpy(np.int64)

    def fill_float(key: str, default: float) -> np.ndarray:
        z = np.full((B, B), default, dtype=np.float64)
        if key in df.columns:
            z[s_idx, t_idx] = df[key].to_numpy(dtype=np.float64)
        return z

    p = fill_float("P_density", 0.0)
    n_syn = fill_float("n_synapses", 0.0)
    mu_w = fill_float("mu_weight", np.nan)
    sig_w = fill_float("sigma_weight", np.nan)
    mu_d = fill_float("mu_dist", np.nan)
    sig_d = fill_float("sigma_dist", np.nan)
    n_src_m = fill_float("n_src", np.nan)
    n_tgt_m = fill_float("n_tgt", np.nan)

    return {
        "p_density": p,
        "mu_weight": mu_w,
        "sigma_weight": sig_w,
        "mu_dist": mu_d,
        "sigma_dist": sig_d,
        "n_synapses": n_syn,
        "n_src": n_src_m,
        "n_tgt": n_tgt_m,
        "num_bins": B,
        "src_labels": src_labels_per_bin(df, B),
        "tgt_labels": tgt_labels_per_bin(df, B),
    }


def permute_presynaptic_bundle(matrices: dict[str, Any], seed: int) -> dict[str, Any]:
    """Copy blueprint matrices with presynaptic (row) axis randomly permuted.

    New row ``s`` copies pathways from old presynaptic bin ``perm[s]``. ``tgt_labels``
    are unchanged; ``src_labels`` follow the permuted presynaptic identity. Intended
    as a **shuffled-topology** baseline for learning comparisons (not exact rewiring).
    """
    rng = np.random.default_rng(int(seed))
    B = int(matrices["num_bins"])
    perm = rng.permutation(B).astype(np.int64, copy=False)
    out = dict(matrices)
    for k in (
        "p_density",
        "mu_weight",
        "sigma_weight",
        "mu_dist",
        "sigma_dist",
        "n_synapses",
        "n_src",
        "n_tgt",
    ):
        a = np.asarray(matrices[k], dtype=np.float64, copy=False)
        out[k] = np.array(a[perm, :], copy=True, dtype=np.float64)
    lbl = list(matrices["src_labels"])
    out["src_labels"] = [lbl[int(perm[s])] for s in range(B)]
    return out


def n_src_per_bin(matrices: dict[str, Any]) -> np.ndarray:
    """Biological presynaptic neuron count per bin ``b`` (length ``B``).

    Uses ``matrices["n_src"][s, t]``, which is constant in ``t`` for production
    blueprints; we take ``nanmax`` over ``t`` for robustness.
    """
    nsrc = np.asarray(matrices["n_src"], dtype=np.float64)
    B = int(matrices["num_bins"])
    if nsrc.shape != (B, B):
        raise ValueError(f"n_src shape {nsrc.shape} != ({B}, {B})")
    out = np.zeros(B, dtype=np.float64)
    for s in range(B):
        col = nsrc[s, :]
        mx = np.nanmax(col)
        if not math.isfinite(mx) or mx <= 0:
            raise ValueError(f"Invalid n_src for bin {s}: {col!r}")
        out[s] = mx
    return out


def biological_n_per_bin(
    matrices: dict[str, Any],
    *,
    lambda_scale: float,
    n_min: int,
    max_total_neurons: int,
) -> np.ndarray:
    """Per-bin widths ``n_b`` from ``lambda_scale * n_src`` with floor and total cap.

    If ``sum(raw) > max_total_neurons``, apply proportional shrink then deterministic
    decrements from largest bins (never below ``n_min``) until ``sum <= cap``.
    """
    if n_min < 1:
        raise ValueError("n_min must be >= 1")
    if max_total_neurons < 1:
        raise ValueError("max_total_neurons must be >= 1")
    src_counts = n_src_per_bin(matrices)
    raw = np.maximum(int(n_min), np.round(float(lambda_scale) * src_counts).astype(np.int64))
    total = int(raw.sum())
    if total <= max_total_neurons:
        return raw
    factor = float(max_total_neurons) / float(total)
    n = np.maximum(int(n_min), np.floor(raw.astype(np.float64) * factor).astype(np.int64))
    B = len(n)
    while int(n.sum()) > max_total_neurons:
        order = np.argsort(-n, kind="stable")
        reduced = False
        for j in order:
            if int(n[j]) > int(n_min):
                n[j] -= 1
                reduced = True
                break
        if not reduced:
            raise ValueError(
                f"Cannot satisfy max_total_neurons={max_total_neurons} with n_min={n_min} "
                f"(current sum={int(n.sum())}, B={B})"
            )
    return n


def blueprint_summary(matrices: dict[str, Any]) -> dict[str, Any]:
    """Small stats dict for logging."""
    p = matrices["p_density"]
    return {
        "num_bins": int(matrices["num_bins"]),
        "p_density_min": float(np.nanmin(p)),
        "p_density_max": float(np.nanmax(p)),
        "n_blocks_nonzero_p": int(np.sum(p > 0)),
    }

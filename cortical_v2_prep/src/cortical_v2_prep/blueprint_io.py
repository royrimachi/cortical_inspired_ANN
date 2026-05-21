"""Blueprint CSV loading (mirrors nn_model.blueprint semantics)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_blueprint_dataframe(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, na_values=["", "NA", "nan"])


def infer_num_bins(df: pd.DataFrame) -> int:
    nb = int(max(df["src_bin"].max(), df["tgt_bin"].max())) + 1
    if nb < 1:
        raise ValueError("invalid bin count")
    return nb


def src_labels_per_bin(df: pd.DataFrame, num_bins: int) -> list[str]:
    out: list[str] = []
    for b in range(num_bins):
        sub = df.loc[df["src_bin"] == b, "src_label"]
        if len(sub) == 0:
            raise ValueError(f"No row with src_bin={b}")
        out.append(str(sub.iloc[0]))
    return out


def tgt_labels_per_bin(df: pd.DataFrame, num_bins: int) -> list[str]:
    out: list[str] = []
    for b in range(num_bins):
        sub = df.loc[df["tgt_bin"] == b, "tgt_label"]
        if len(sub) == 0:
            raise ValueError(f"No row with tgt_bin={b}")
        out.append(str(sub.iloc[0]))
    return out


def load_blueprint_matrices(csv_path: Path) -> dict[str, Any]:
    df = load_blueprint_dataframe(csv_path)
    B = infer_num_bins(df)
    s_idx = df["src_bin"].to_numpy(np.int64)
    t_idx = df["tgt_bin"].to_numpy(np.int64)

    def fill_float(key: str, default: float) -> np.ndarray:
        z = np.full((B, B), default, dtype=np.float64)
        if key in df.columns:
            z[s_idx, t_idx] = df[key].to_numpy(dtype=np.float64)
        return z

    return {
        "p_density": fill_float("P_density", 0.0),
        "mu_weight": fill_float("mu_weight", np.nan),
        "sigma_weight": fill_float("sigma_weight", np.nan),
        "mu_dist": fill_float("mu_dist", np.nan),
        "sigma_dist": fill_float("sigma_dist", np.nan),
        "n_synapses": fill_float("n_synapses", 0.0),
        "n_src": fill_float("n_src", np.nan),
        "n_tgt": fill_float("n_tgt", np.nan),
        "num_bins": B,
        "src_labels": src_labels_per_bin(df, B),
        "tgt_labels": tgt_labels_per_bin(df, B),
    }


def n_src_per_bin(matrices: dict[str, Any]) -> np.ndarray:
    nsrc = np.asarray(matrices["n_src"], dtype=np.float64)
    B = int(matrices["num_bins"])
    out = np.zeros(B, dtype=np.float64)
    for s in range(B):
        col = nsrc[s, :]
        mx = np.nanmax(col)
        if not math.isfinite(mx) or mx <= 0:
            raise ValueError(f"Invalid n_src for bin {s}")
        out[s] = mx
    return out


def dale_sign_from_label(label: str) -> float:
    s = str(label).strip()
    return 1.0 if s.endswith("_PC") else -1.0


def dale_sign_from_src_labels(labels: list[str]) -> np.ndarray:
    return np.array([dale_sign_from_label(L) for L in labels], dtype=np.float64)


def block_mask_from_p_density(p_density: np.ndarray, tau: float) -> np.ndarray:
    return (p_density > tau).astype(bool)

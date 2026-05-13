"""Load 16×16 tensors from biological_blueprint.csv."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nn_model.config import default_blueprint_path


def load_blueprint_matrices(
    csv_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Read blueprint CSV and return dense 16×16 arrays indexed by (src_bin, tgt_bin).

    Keys:
      p_density, mu_weight, mu_dist, n_synapses
    All finite where defined; mu_weight may contain NaN for absent pathways.
    """
    path = default_blueprint_path() if csv_path is None else Path(csv_path)
    df = pd.read_csv(path, na_values=["", "NA", "nan"])

    def fill(key: str, default: float = np.nan) -> np.ndarray:
        z = np.full((16, 16), default, dtype=np.float64)
        s = df["src_bin"].to_numpy(np.int64)
        t = df["tgt_bin"].to_numpy(np.int64)
        z[s, t] = df[key].to_numpy(dtype=np.float64)
        return z

    return {
        "p_density": fill("P_density"),
        "mu_weight": fill("mu_weight"),
        "mu_dist": fill("mu_dist"),
        "n_synapses": fill("n_synapses", default=0.0),
    }


def blueprint_summary(matrices: dict[str, np.ndarray]) -> dict[str, Any]:
    """Small stats dict for logging."""
    p = matrices["p_density"]
    return {
        "p_density_min": float(np.nanmin(p)),
        "p_density_max": float(np.nanmax(p)),
        "n_blocks_nonzero_p": int(np.sum(p > 0)),
    }

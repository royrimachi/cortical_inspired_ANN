#!/usr/bin/env python3
"""CLI: save bin-level strength matrix PNG from artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cortical_v2_prep.config import load_config
from cortical_v2_prep.viz import load_prep_artifacts, plot_bin_strength_matrix


def generate_strength_matrix_plot(artifacts_dir: Path | None = None) -> Path:
    art = Path(artifacts_dir or _ROOT / "artifacts").resolve()
    data = load_prep_artifacts(art)
    fig = plot_bin_strength_matrix(data["blocks"], data["src_labels"], data["M_bin"])
    out = art / "cortical_strength_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"Saved strength matrix -> {out}")
    return out


_THESIS_ARTIFACTS = _ROOT / "artifacts" / "H512_within_fixedk_pure"


if __name__ == "__main__":
    art = _THESIS_ARTIFACTS if _THESIS_ARTIFACTS.is_dir() else load_config().artifacts_dir
    generate_strength_matrix_plot(art)

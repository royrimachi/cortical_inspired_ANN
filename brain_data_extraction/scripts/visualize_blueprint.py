#!/usr/bin/env python3
"""Load biological_blueprint.csv and write sanity heatmaps and feedforward figures.

Outputs (default directory: brain_data_extraction/plots/):
  - connectivity_heatmap.png         — linear P_density
  - connectivity_log_heatmap.png     — log10(P_density), zeros masked (grey)
  - weight_heatmap.png               — linear mu_weight (magma; grey = no data)
  - connectivity_ei_split.png        — two log10 panels: PC sources vs inhibitory sources
  - l4_pc_drive_p_density.png        — bar chart L4_PC → all targets (P_density)

Axis labels use ``bin_label`` from ``mock_extraction._common`` (same bin order as extraction).

Dependencies: numpy, pandas, matplotlib. Example isolated env::

    conda create -n tfg_viz python=3.11 numpy pandas matplotlib -c conda-forge
    conda activate tfg_viz
    python visualize_blueprint.py

Using a separate lightweight env avoids pulling matplotlib into heavy HPC / BBP stacks;
``bbp_env`` is also fine if matplotlib is already installed there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from mock_extraction._common import bin_label  # noqa: E402

_EXTRACTION_ROOT = _SCRIPTS.parent
_DEFAULT_CSV = _EXTRACTION_ROOT / "data" / "generated" / "prod-run" / "biological_blueprint.csv"
_DEFAULT_OUT = _EXTRACTION_ROOT / "plots"

_BAD_COLOR = "#b0b0b0"
_WEIGHT_CMAP = "magma"

# L23 bins 0–3, L4 bins 4–7 (row-major layer order in bin_index)
_L23_SLICE = slice(0, 4)
_L4_SLICE = slice(4, 8)
# bin_index = layer*4 + cell; PC is cell index 0 → bins 0,4,8,12
_L4_PC_SRC = 4


def _row_is_pc() -> np.ndarray:
    """Shape (16, 16): True where presynaptic bin (row) is PC (excitatory principal)."""
    col = np.arange(16, dtype=np.int64)[:, None] % 4 == 0
    return np.broadcast_to(col, (16, 16))


def _log10_p_masked(p_mat: np.ndarray) -> np.ma.MaskedArray:
    log10_p = np.log10(p_mat)
    return np.ma.masked_where(p_mat <= 0.0, log10_p)


def _default_csv() -> Path:
    return _DEFAULT_CSV


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", "NA", "nan"])
    n = len(df)
    if n != 256:
        raise SystemExit(f"Expected 256 rows, got {n}")

    pairs = df[["src_bin", "tgt_bin"]].drop_duplicates()
    if len(pairs) != 256:
        raise SystemExit(f"Expected 256 unique (src_bin, tgt_bin) pairs, got {len(pairs)}")

    for col in ("src_bin", "tgt_bin"):
        if not df[col].between(0, 15).all():
            raise SystemExit(f"{col} must be in 0..15")

    if not np.isfinite(df["P_density"].to_numpy()).all() or (df["P_density"] < 0).any():
        raise SystemExit("P_density must be finite and non-negative")

    return df


def build_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P[src,tgt], W[src,tgt], n_syn[src,tgt] as float64 (n_syn as float for ma)."""
    p = np.zeros((16, 16), dtype=np.float64)
    w = np.full((16, 16), np.nan, dtype=np.float64)
    ns = np.zeros((16, 16), dtype=np.float64)

    src = df["src_bin"].to_numpy(dtype=np.int64)
    tgt = df["tgt_bin"].to_numpy(dtype=np.int64)
    p[src, tgt] = df["P_density"].to_numpy(dtype=np.float64)
    w[src, tgt] = df["mu_weight"].to_numpy(dtype=np.float64)
    ns[src, tgt] = df["n_synapses"].to_numpy(dtype=np.float64)
    return p, w, ns


def print_summary(df: pd.DataFrame, p: np.ndarray, w: np.ndarray, ns: np.ndarray) -> None:
    pdens = df["P_density"]
    n_zero_syn = int((df["n_synapses"] == 0).sum())
    n_nan_w = int(df["mu_weight"].isna().sum())
    print("--- biological_blueprint sanity ---", file=sys.stderr)
    print(
        f"rows: {len(df)}  n_synapses==0: {n_zero_syn}  NaN mu_weight: {n_nan_w}", file=sys.stderr
    )
    print(
        f"P_density min/median/max: {pdens.min():.6g} / {pdens.median():.6g} / {pdens.max():.6g}",
        file=sys.stderr,
    )
    print(f"sum(n_synapses): {int(df['n_synapses'].sum())}", file=sys.stderr)

    block = p[_L4_SLICE, _L23_SLICE]
    print(
        f"L4→L23 block P_density: min={block.min():.6g} max={block.max():.6g} mean={block.mean():.6g}",
        file=sys.stderr,
    )
    diag = np.diag(p)
    print(
        f"main-diagonal P_density: min={diag.min():.6g} max={diag.max():.6g} mean={diag.mean():.6g}",
        file=sys.stderr,
    )


def _tick_labels() -> list[str]:
    return [bin_label(i) for i in range(16)]


def _save_heatmap(
    data: np.ndarray,
    title: str,
    cbar_label: str,
    out_path: Path,
    dpi: int,
    *,
    cmap_name: str = "cividis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color=_BAD_COLOR)

    im = ax.imshow(
        data,
        origin="upper",
        aspect="equal",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    labels = _tick_labels()
    ax.set_xticks(np.arange(16))
    ax.set_yticks(np.arange(16))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("target bin (postsynaptic)")
    ax.set_ylabel("source bin (presynaptic)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_ei_split(
    p_mat: np.ndarray,
    out_path: Path,
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    base = _log10_p_masked(p_mat)
    row_pc = _row_is_pc()
    exc = np.ma.masked_where(~row_pc, np.ma.copy(base))
    inh = np.ma.masked_where(row_pc, np.ma.copy(base))

    v = np.concatenate([exc.compressed(), inh.compressed()])
    if v.size == 0:
        vmin, vmax = -6.0, 0.0
    else:
        vmin, vmax = float(v.min()), float(v.max())

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color=_BAD_COLOR)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    labels = _tick_labels()
    kw = dict(
        origin="upper",
        aspect="equal",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    for ax, data, title in (
        (
            ax_l,
            exc,
            "log10(P_density) — excitatory sources (PC bins only); grey = other rows or P≤0",
        ),
        (
            ax_r,
            inh,
            "log10(P_density) — inhibitory sources (PV, SST, VIP); grey = PC rows or P≤0",
        ),
    ):
        im = ax.imshow(data, **kw)
        ax.set_xticks(np.arange(16))
        ax.set_yticks(np.arange(16))
        ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("target bin (postsynaptic)")
        ax.set_ylabel("source bin (presynaptic)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log10(P_density)")

    fig.suptitle("E/I split by presynaptic cell class (shared color scale)", fontsize=12)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _save_l4_pc_drive_bar(p_mat: np.ndarray, out_path: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    y = p_mat[_L4_PC_SRC, :].astype(np.float64)
    x = np.arange(16)
    labels = _tick_labels()

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.bar(x, y, color="#3d6d9e", edgecolor="#1a3350", linewidth=0.4, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("P_density")
    ax.set_xlabel("target bin (postsynaptic)")
    ax.set_title("L4_PC → all targets (total pathway density)")
    ax.set_ylim(0.0, max(float(y.max()) * 1.08, 1e-6))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=_default_csv(), help="biological_blueprint.csv")
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUT, help="Directory for PNGs")
    p.add_argument("--dpi", type=int, default=150, help="Figure DPI")
    args = p.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate(args.csv)
    p_mat, w_mat, ns_mat = build_matrices(df)
    print_summary(df, p_mat, w_mat, ns_mat)

    # 1) Linear P_density
    out_linear = args.output_dir / "connectivity_heatmap.png"
    _save_heatmap(
        p_mat,
        "P_density (linear)",
        "P_density",
        out_linear,
        args.dpi,
        cmap_name="viridis",
        vmin=0.0,
        vmax=None,
    )

    # 2) log10 P_density — mask zeros / non-positive
    log_p = np.log10(p_mat)
    log_masked = np.ma.masked_where(p_mat <= 0.0, log_p)
    out_log = args.output_dir / "connectivity_log_heatmap.png"
    _save_heatmap(
        log_masked,
        "log10(P_density); grey = no synaptic mass (P_density≤0)",
        "log10(P_density)",
        out_log,
        args.dpi,
        cmap_name="magma",
        vmin=None,
        vmax=None,
    )

    # 3) mu_weight — magma + grey: mid-range is purple/pink, distinct from neutral grey
    w_show = np.ma.masked_where((ns_mat <= 0) | ~np.isfinite(w_mat), w_mat)
    out_w = args.output_dir / "weight_heatmap.png"
    _save_heatmap(
        w_show,
        "mu_weight (linear); grey = no synapses or missing weight",
        "mu_weight",
        out_w,
        args.dpi,
        cmap_name=_WEIGHT_CMAP,
        vmin=None,
        vmax=None,
    )

    out_ei = args.output_dir / "connectivity_ei_split.png"
    _save_ei_split(p_mat, out_ei, args.dpi)

    out_l4 = args.output_dir / "l4_pc_drive_p_density.png"
    _save_l4_pc_drive_bar(p_mat, out_l4, args.dpi)

    print(f"Wrote {out_linear}", file=sys.stderr)
    print(f"Wrote {out_log}", file=sys.stderr)
    print(f"Wrote {out_w}", file=sys.stderr)
    print(f"Wrote {out_ei}", file=sys.stderr)
    print(f"Wrote {out_l4}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

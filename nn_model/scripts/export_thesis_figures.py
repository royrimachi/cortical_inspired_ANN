#!/usr/bin/env python3
"""Export thesis figures: biological weight panels from thesis-suite runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
_SCRIPTS = _ROOT / "scripts"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from nn_model.run_layout import resolve_run_dir  # noqa: E402
from nn_model_biological.common.eval import load_model_from_run  # noqa: E402
from nn_model_biological.common.viz import (  # noqa: E402
    _offsets_numpy,
    downsample_matrix,
    downsample_routed_columns,
    gate_weight_decomposition,
    plastic_increment,
    plot_gate_biases,
    plot_weight_panels,
)
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell  # noqa: E402

from thesis_suite_figures import MEMORIA_FIGURES  # noqa: E402

DEFAULT_WEIGHT_RUN = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"

# Gate → presynaptic population (column mask); colours for combined reconfig figure.
_GATE_ROUTE = (
    ("r", "col_mask_pv", "PV (gate $r$)", "#d62728"),
    ("z", "col_mask_sst", "SST (gate $z$)", "#1f77b4"),
    ("z", "col_mask_vip", "VIP (gate $z$)", "#17becf"),
    ("h", "col_mask_pc", "PC (gate $h$)", "#2ca02c"),
)


def _hidden_size(cell: CorticallyGatedResidualGRUCell) -> int:
    return int(cell.gates_r.W_bio.shape[0])


def _hidden_extent(H: int) -> tuple[float, float, float, float]:
    """Map downsampled raster pixels to hidden-unit indices 0 … H−1."""
    return (0.0, float(H - 1), float(H - 1), 0.0)


def _annotate_hidden_weight_axes(
    ax: plt.Axes,
    cell: CorticallyGatedResidualGRUCell,
    *,
    draw_bin_grid: bool = True,
) -> None:
    """Label axes in full $H$ space; optional white lines at cortical bin boundaries."""
    H = _hidden_size(cell)
    major = [0, H // 4, H // 2, (3 * H) // 4, H - 1]
    ax.set_xticks(major)
    ax.set_yticks(major)
    ax.set_xlabel("presynaptic index")
    ax.set_ylabel("postsynaptic index")

    if draw_bin_grid:
        off = _offsets_numpy(cell.offsets)
        for s in range(1, len(off) - 1):
            b = int(off[s])
            if 0 < b < H:
                ax.axvline(b, color="white", lw=0.45, alpha=0.4, zorder=3)
                ax.axhline(b, color="white", lw=0.45, alpha=0.4, zorder=3)


def _norm99(arr: np.ndarray) -> np.ndarray:
    pos = arr[arr > 0]
    vmax = float(np.percentile(pos, 99.5)) if pos.size else 1.0
    return np.clip(arr / max(vmax, 1e-12), 0.0, 1.0)


@torch.no_grad()
def _mask_relative_shift(
    cell: CorticallyGatedResidualGRUCell, gate: str, col_mask_name: str
) -> float:
    """‖W_eff − W_bio‖_F / ‖W_bio‖_F on presynaptic columns (percent)."""
    parts = gate_weight_decomposition(cell, gate)
    col_mask = getattr(cell, col_mask_name).view(1, -1).float()
    delta = (parts["W_eff"] - parts["W_bio"]) * col_mask
    num = torch.linalg.norm(delta).item()
    den = torch.linalg.norm(parts["W_bio"] * col_mask).item()
    return 100.0 * num / den if den > 0 else float("nan")


def print_mask_reconfig_stats(cell: CorticallyGatedResidualGRUCell) -> None:
    routes = (
        ("r", "col_mask_pv", "PV → gate r"),
        ("z", "col_mask_sst", "SST → gate z"),
        ("z", "col_mask_vip", "VIP → gate z"),
        ("h", "col_mask_pc", "PC → gate h"),
    )
    print("Column-masked ||W_eff - W_bio||_F / ||W_bio||_F (%):")
    for gate, mask_name, label in routes:
        pct = _mask_relative_shift(cell, gate, mask_name)
        print(f"  {label}: {pct:.1f}%")


@torch.no_grad()
def _masked_abs_incw(cell: CorticallyGatedResidualGRUCell, gate: str, col_mask_name: str) -> np.ndarray:
    stack = getattr(cell, f"gates_{gate}")
    col_mask = getattr(cell, col_mask_name)
    inc = plastic_increment(stack).detach().float().cpu().abs().numpy()
    return inc * col_mask.view(1, -1).cpu().numpy()


def _col_mask_1d(cell: CorticallyGatedResidualGRUCell, col_mask_name: str) -> np.ndarray:
    return getattr(cell, col_mask_name).detach().cpu().numpy().reshape(-1)


def _bright_layer_display(
    cell: CorticallyGatedResidualGRUCell,
    gate: str,
    col_mask_name: str,
    *,
    downsample: int,
) -> np.ndarray:
    """|incW| on routed columns; mask-aware downsample then percentile scaling."""
    raw = _masked_abs_incw(cell, gate, col_mask_name)
    ds = downsample_routed_columns(raw, _col_mask_1d(cell, col_mask_name), size=downsample)
    return _bright_array(ds)


def _bright_array(raw: np.ndarray, *, percentile: float = 95.0) -> np.ndarray:
    pos = raw[raw > 0]
    vmax = float(np.percentile(pos, percentile)) if pos.size else 1.0
    return np.clip(raw / max(vmax, 1e-12), 0.0, 1.0)


def _rgb_reconfig_composite(
    cell: CorticallyGatedResidualGRUCell,
    *,
    downsample: int = 160,
) -> np.ndarray:
    """Single RGB map: |incW| per gate, masked to presynaptic route, additive colour blend."""
    # (gate, column mask, RGB tint) — disjoint column routes, same H×H canvas
    routes = (
        ("r", "col_mask_pv", (1.0, 0.22, 0.18)),
        ("z", "col_mask_sst", (0.28, 0.52, 1.0)),
        ("z", "col_mask_vip", (0.22, 1.0, 1.0)),
        ("h", "col_mask_pc", (0.30, 1.0, 0.38)),
    )
    rgb: np.ndarray | None = None
    for gate, mask_name, tint in routes:
        layer = _bright_layer_display(cell, gate, mask_name, downsample=downsample)
        tint_arr = np.asarray(tint, dtype=np.float32)
        contrib = layer[..., None] * tint_arr
        rgb = contrib if rgb is None else rgb + contrib
    assert rgb is not None
    rgb = np.clip(rgb, 0.0, 1.0)
    # Slight gamma lift so mid-range plasticity reads clearly on paper/PDF.
    return np.power(rgb, 0.82)


def export_reconfig_by_gate_routing(
    cell: CorticallyGatedResidualGRUCell,
    out_dir: Path,
    *,
    src_labels: list[str] | None = None,
    downsample: int = 160,
) -> Path:
    """One RGB heatmap: gate r (PV, red), z (SST blue / VIP cyan), h (PC, green)."""
    from matplotlib.patches import Patch

    H = _hidden_size(cell)
    rgb = _rgb_reconfig_composite(cell, downsample=downsample)
    fig, ax = plt.subplots(figsize=(7.2, 6.8))
    ax.imshow(
        rgb,
        aspect="equal",
        interpolation="nearest",
        extent=_hidden_extent(H),
        origin="upper",
    )
    _annotate_hidden_weight_axes(ax, cell)
    legend_handles = [
        Patch(facecolor=(1.0, 0.22, 0.18), edgecolor="0.3", label=r"$r$ / PV"),
        Patch(facecolor=(0.28, 0.52, 1.0), edgecolor="0.3", label=r"$z$ / SST"),
        Patch(facecolor=(0.22, 1.0, 1.0), edgecolor="0.3", label=r"$z$ / VIP"),
        Patch(facecolor=(0.30, 1.0, 0.38), edgecolor="0.3", label=r"$h$ / PC"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.9)
    out = out_dir / "thesis_weight_reconfig_by_gate.png"
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def export_gate_r_reconfig_pv_only(
    cell: CorticallyGatedResidualGRUCell,
    out_dir: Path,
    *,
    src_labels: list[str] | None = None,
    downsample: int = 160,
) -> Path:
    """Gate $r$ only: $|\\mathrm{incW}|$ on PV presynaptic columns (theoretically exclusive)."""
    H = _hidden_size(cell)
    layer = _masked_abs_incw(cell, "r", "col_mask_pv")
    ds = downsample_routed_columns(layer, _col_mask_1d(cell, "col_mask_pv"), size=downsample)
    v95 = float(np.percentile(ds[ds > 0], 99.5)) if np.any(ds > 0) else 1.0
    fig, ax = plt.subplots(figsize=(7.0, 6.6))
    im = ax.imshow(
        ds,
        cmap="magma",
        vmin=0.0,
        vmax=v95,
        aspect="equal",
        extent=_hidden_extent(H),
        origin="upper",
    )
    _annotate_hidden_weight_axes(ax, cell)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    out = out_dir / "thesis_weight_gate_r_reconfig_pv.png"
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def export_weight_panels(run_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best_model.pt"
    if not ckpt.is_file():
        print(f"WARNING: no {ckpt}; skipping weight panels")
        return []

    model, cfg, _dev, _cache, _perm, _meta = load_model_from_run(run_dir, device="cpu")
    cell = model.cell
    prep_src = _ROOT.parent / "cortical_v2_prep" / "src"
    if str(prep_src) not in sys.path:
        sys.path.insert(0, str(prep_src))
    from cortical_v2_prep.viz import load_prep_artifacts

    data = load_prep_artifacts(cfg.cell.artifacts_dir)
    src_labels = data["src_labels"]
    saved: list[Path] = []
    for gate in ("r", "z", "h"):
        parts = gate_weight_decomposition(cell, gate)
        fig = plot_weight_panels(
            parts["W_bio"],
            parts["incW"],
            parts["W_eff"],
            gate=gate,
            title=f"Gate {gate} ($W_\\mathrm{{bio}}$, plasticity, $W_\\mathrm{{eff}}$)",
        )
        out = out_dir / f"thesis_weight_gate_{gate}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")
        saved.append(out)

    if isinstance(cell, CorticallyGatedResidualGRUCell):
        print_mask_reconfig_stats(cell)
        saved.append(export_reconfig_by_gate_routing(cell, out_dir, src_labels=src_labels))
        saved.append(export_gate_r_reconfig_pv_only(cell, out_dir, src_labels=src_labels))

    fig_b = plot_gate_biases(cell, src_labels, title="Learned gate biases")
    out_b = out_dir / "thesis_gate_biases.png"
    fig_b.savefig(out_b, dpi=200, bbox_inches="tight")
    plt.close(fig_b)
    print(f"Saved {out_b}")
    saved.append(out_b)
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Export thesis weight/bias figures.")
    p.add_argument("--run-id", default=DEFAULT_WEIGHT_RUN)
    args = p.parse_args()

    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    run_dir = resolve_run_dir(args.run_id, root=_ROOT)
    if run_dir is None:
        raise SystemExit(f"Run directory not found for {args.run_id!r}")
    print(f"Weight export run: {run_dir}")
    export_weight_panels(run_dir, MEMORIA_FIGURES)


if __name__ == "__main__":
    main()

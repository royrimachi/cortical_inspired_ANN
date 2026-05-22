"""Visualization helpers for cortical_v2_prep artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from cortical_v2_prep.config import PrepConfig

__all__ = [
    "load_prep_artifacts",
    "build_bin_sign_grid",
    "build_bin_strength_grid",
    "plot_bin_sign_matrix",
    "plot_bin_strength_matrix",
    "plot_M_bin_heatmap",
    "plot_w_bio_dense_preview",
    "plot_mnist_cache_gallery",
    "stitch_w_bio_dense",
    "w_bio_mass_min_stats",
]


def load_prep_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    """Load topology, blocks, manifest, and derived fields."""
    art = Path(artifacts_dir).expanduser().resolve()
    topo = torch.load(art / "topology.pt", map_location="cpu", weights_only=True)
    blocks = torch.load(art / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
    src_labels = list(topo["src_labels"])
    m_bin = topo["M"].numpy().astype(bool)
    n_per_bin = topo["n_per_bin"].numpy()
    offsets = topo["offsets"].numpy()
    dale = topo["dale_sign"].numpy()
    h = int(n_per_bin.sum())
    return {
        "artifacts_dir": art,
        "topology": topo,
        "blocks": blocks,
        "manifest": manifest,
        "src_labels": src_labels,
        "M_bin": m_bin,
        "n_per_bin": n_per_bin,
        "offsets": offsets,
        "dale_sign": dale,
        "H": h,
        "num_bins": int(m_bin.shape[0]),
    }


def stitch_w_bio_dense(
    blocks: dict[str, torch.Tensor],
    offsets: np.ndarray,
    m_bin: np.ndarray,
) -> np.ndarray:
    """Stitch block dict to dense [H,H] numpy (rows=target, cols=source)."""
    h = int(offsets[-1])
    w = np.zeros((h, h), dtype=np.float32)
    b = int(m_bin.shape[0])
    for s in range(b):
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        for t in range(b):
            if not bool(m_bin[s, t]):
                continue
            key = f"s_{s:02d}_t_{t:02d}"
            block = blocks[key].float().numpy()
            t0, t1 = int(offsets[t]), int(offsets[t + 1])
            w[t0:t1, s0:s1] = block
    return w


def _bin_tick_labels(src_labels: list[str]) -> list[str]:
    return [f"{i:02d}\n{lab}" for i, lab in enumerate(src_labels)]


def build_bin_sign_grid(
    blocks: dict[str, torch.Tensor],
    src_labels: list[str],
    m_bin: np.ndarray,
) -> np.ndarray:
    """B×B grid: +1 excitatory, -1 inhibitory, 0 inactive."""
    b = len(src_labels)
    if m_bin.shape != (b, b):
        raise ValueError(f"M_bin shape {m_bin.shape} != ({b}, {b})")
    grid = np.zeros((b, b), dtype=np.float32)
    for t in range(b):
        for s in range(b):
            if not bool(m_bin[s, t]):
                continue
            key = f"s_{s:02d}_t_{t:02d}"
            if key not in blocks:
                continue
            grid[t, s] = 1.0 if float(blocks[key].mean()) > 0 else -1.0
    return grid


def build_bin_strength_grid(
    blocks: dict[str, torch.Tensor],
    src_labels: list[str],
    m_bin: np.ndarray,
) -> np.ndarray:
    """B×B mean |W| per active block."""
    b = len(src_labels)
    grid = np.zeros((b, b), dtype=np.float32)
    for t in range(b):
        for s in range(b):
            if not bool(m_bin[s, t]):
                continue
            key = f"s_{s:02d}_t_{t:02d}"
            if key in blocks:
                grid[t, s] = float(blocks[key].abs().mean().item())
    return grid


def plot_bin_sign_matrix(
    blocks: dict[str, torch.Tensor],
    src_labels: list[str],
    m_bin: np.ndarray,
    *,
    title: str = "Cortical connectivity sign (bin level)",
) -> Figure:
    """Plot Dale sign summary per active source→target bin pair."""
    grid = build_bin_sign_grid(blocks, src_labels, m_bin)
    b = len(src_labels)
    fig, ax = plt.subplots(figsize=(max(8, b * 0.55), max(7, b * 0.5)))
    ax.matshow(grid, cmap="bwr", vmin=-1.5, vmax=1.5)
    ax.set_xticks(np.arange(-0.5, b, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, b, 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)
    ax.set_xticks(np.arange(b))
    ax.set_yticks(np.arange(b))
    ax.set_xticklabels(_bin_tick_labels(src_labels), rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(src_labels, fontsize=9)
    ax.set_xlabel("Source (presynaptic bin)", fontsize=11, labelpad=12)
    ax.set_ylabel("Target (postsynaptic bin)", fontsize=11)
    ax.set_title(
        title + "\nRed = excitatory (+)  Blue = inhibitory (-)  Gray = inactive",
        fontsize=11,
        pad=14,
    )
    for t in range(b):
        for s in range(b):
            val = grid[t, s]
            if val > 0:
                ax.text(s, t, "+", va="center", ha="center", fontsize=10, fontweight="bold")
            elif val < 0:
                ax.text(s, t, "-", va="center", ha="center", fontsize=11, fontweight="bold")
            elif not bool(m_bin[s, t]):
                ax.text(s, t, ".", va="center", ha="center", color="gray", fontsize=9)
    fig.tight_layout()
    return fig


def plot_bin_strength_matrix(
    blocks: dict[str, torch.Tensor],
    src_labels: list[str],
    m_bin: np.ndarray,
    *,
    title: str = "Mean |W_bio| per bin block",
) -> Figure:
    """Plot mean absolute weight per active block."""
    grid = build_bin_strength_grid(blocks, src_labels, m_bin)
    b = len(src_labels)
    fig, ax = plt.subplots(figsize=(max(9, b * 0.6), max(7, b * 0.5)))
    im = ax.matshow(grid, cmap="YlOrRd")
    fig.colorbar(im, ax=ax, label="mean |W|")
    ax.set_xticks(np.arange(-0.5, b, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, b, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
    ax.set_xticks(np.arange(b))
    ax.set_yticks(np.arange(b))
    ax.set_xticklabels(_bin_tick_labels(src_labels), rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(src_labels, fontsize=9)
    ax.set_xlabel("Source (presynaptic bin)", fontsize=11, labelpad=12)
    ax.set_ylabel("Target (postsynaptic bin)", fontsize=11)
    ax.set_title(title, fontsize=11, pad=14)
    for t in range(b):
        for s in range(b):
            val = grid[t, s]
            if val > 0:
                ax.text(s, t, f"{val:.3f}", va="center", ha="center", fontsize=7)
    fig.tight_layout()
    return fig


def plot_M_bin_heatmap(
    m_bin: np.ndarray,
    src_labels: list[str],
    *,
    title: str = "Structural mask M (active bin pairs)",
) -> Figure:
    """Binary heatmap of allowed bin-level connections."""
    b = len(src_labels)
    fig, ax = plt.subplots(figsize=(max(7, b * 0.5), max(6, b * 0.45)))
    ax.matshow(m_bin.astype(float), cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(np.arange(b))
    ax.set_yticks(np.arange(b))
    ax.set_xticklabels(_bin_tick_labels(src_labels), rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(src_labels, fontsize=9)
    ax.set_xlabel("Source bin")
    ax.set_ylabel("Target bin")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_w_bio_dense_preview(
    w_dense: np.ndarray,
    *,
    downsample: int = 128,
    log_scale: bool = True,
    title: str = "W_bio dense preview",
) -> Figure:
    """Downsampled heatmap; default log10(|W|+1e-5) for wide dynamic range."""
    import torch.nn.functional as F

    t = torch.from_numpy(w_dense.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    ds = F.interpolate(t, size=(downsample, downsample), mode="area")[0, 0].numpy()
    if log_scale:
        plot_arr = np.log10(np.abs(ds) + 1e-5)
        cmap = "viridis"
        cbar_label = "log10(|W| + 1e-5)"
    else:
        plot_arr = ds
        cmap = "viridis"
        cbar_label = "W"

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(plot_arr, cmap=cmap, aspect="equal")
    fig.colorbar(im, ax=ax, label=cbar_label)
    ax.set_title(title + f" ({downsample}×{downsample} area downsample)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def w_bio_mass_min_stats(
    w_dense: np.ndarray,
    m_bin: np.ndarray,
    *,
    mass_min: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """Count active synapses at the mass_min floor (|W| ≈ mass_min after extract)."""
    mass_min = float(mass_min)
    on_mask = w_dense != 0
    n_active = int(on_mask.sum())
    if n_active == 0:
        return {
            "mass_min": mass_min,
            "n_active": 0,
            "n_at_mass_min": 0,
            "frac_at_mass_min": 0.0,
            "n_above_mass_min": 0,
        }
    abs_w = np.abs(w_dense[on_mask])
    at_min = np.isclose(abs_w, mass_min, rtol=rtol, atol=0.0)
    n_at = int(at_min.sum())
    return {
        "mass_min": mass_min,
        "n_active": n_active,
        "n_at_mass_min": n_at,
        "frac_at_mass_min": float(n_at / n_active),
        "n_above_mass_min": int(n_active - n_at),
        "min_abs_active": float(abs_w.min()),
        "max_abs_active": float(abs_w.max()),
    }


def plot_mnist_cache_gallery(
    cache: dict[str, Any],
    *,
    n_show: int = 16,
    seed: int = 0,
) -> tuple[Figure, Figure]:
    """Unpermute train samples (Form A) and raster plots."""
    train_u = cache["train_u"]
    train_y = cache["train_y"]
    perm = cache["perm"].long().view(-1)
    n = min(int(n_show), int(train_u.shape[0]))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(int(train_u.shape[0]), generator=g)[:n]

    ncol = 4
    nrows = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrows, ncol, figsize=(2.2 * ncol, 2.2 * nrows))
    axes_flat = np.atleast_1d(axes).flat
    for pi, i in enumerate(idx.tolist()):
        seq = train_u[i]
        flat = seq.reshape(-1)
        img = torch.zeros(784)
        img[perm] = flat
        ax = axes_flat[pi]
        ax.imshow(img.view(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(int(train_y[i])), fontsize=8)
        ax.axis("off")
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle("p-MNIST samples (display unpermute: img[perm]=flat)")
    fig.tight_layout()

    fig2, ax2 = plt.subplots(1, 4, figsize=(10, 2))
    for j in range(min(4, n)):
        i = int(idx[j])
        raster = train_u[i].reshape(-1).numpy()
        ax2[j].plot(raster, linewidth=0.5)
        ax2[j].set_title(f"digit {int(train_y[i])} (perm order)")
        ax2[j].set_xticks([])
    fig2.tight_layout()
    return fig, fig2


def save_prep_review_plots(cfg: PrepConfig) -> None:
    """Optional batch export to artifacts/ (used by thin CLI wrappers)."""
    data = load_prep_artifacts(cfg.artifacts_dir)
    art = data["artifacts_dir"]
    plot_bin_sign_matrix(
        data["blocks"], data["src_labels"], data["M_bin"]
    ).savefig(art / "cortical_sign_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()
    plot_bin_strength_matrix(
        data["blocks"], data["src_labels"], data["M_bin"]
    ).savefig(art / "cortical_strength_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()
    w = stitch_w_bio_dense(data["blocks"], data["offsets"], data["M_bin"])
    plot_w_bio_dense_preview(w, log_scale=True).savefig(
        art / "w_bio_dense_log_preview.png", dpi=150, bbox_inches="tight"
    )
    plt.close()

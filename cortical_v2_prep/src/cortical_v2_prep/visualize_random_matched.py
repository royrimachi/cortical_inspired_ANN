"""Plots comparing brain H512 artifacts vs random-matched ablation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cortical_v2_prep.blueprint_io import block_mask_from_p_density
from cortical_v2_prep.build_random_matched import (
    _bin_nnz_grid,
    _stitch_dense,
)


def _load_pair(reference_dir: Path, random_dir: Path) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    ref_masks = torch.load(reference_dir / "within_masks.pt", map_location="cpu", weights_only=True)
    rnd_masks = torch.load(random_dir / "within_masks.pt", map_location="cpu", weights_only=True)
    ref_w = torch.load(reference_dir / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    rnd_w = torch.load(random_dir / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    return ref_masks, rnd_masks, ref_w, rnd_w


def _all_nonzero_values(blocks: dict[str, torch.Tensor]) -> np.ndarray:
    vals: list[float] = []
    for key in sorted(blocks.keys()):
        w = blocks[key].detach().cpu().numpy()
        m = w != 0
        if m.any():
            vals.extend(w[m].astype(np.float64).tolist())
    return np.asarray(vals, dtype=np.float64)


def _block_l1_mass(blocks: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in sorted(masks.keys()):
        w = blocks[key].detach().cpu().numpy()
        m = masks[key].detach().cpu().numpy().astype(bool)
        out[key] = float(np.abs(w[m]).sum()) if m.any() else 0.0
    return out


def _mask_jaccard(ref_m: np.ndarray, rnd_m: np.ndarray) -> float:
    a = ref_m.astype(bool)
    b = rnd_m.astype(bool)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / union) if union > 0 else 1.0


def _parse_block_key(key: str) -> tuple[int, int]:
    # keys like s_04_t_08  (src bin, tgt bin)
    parts = key.split("_")
    return int(parts[1]), int(parts[3])


def _resolve_blueprint_csv(manifest: dict, reference_dir: Path) -> Path:
    raw = manifest.get("blueprint_csv")
    if raw:
        p = Path(str(raw)).expanduser()
        if p.is_file():
            return p.resolve()
    fallback = (
        reference_dir.resolve().parents[1]
        / "brain_data_extraction"
        / "data"
        / "generated"
        / "prod-run"
        / "biological_blueprint.csv"
    )
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError("cannot locate biological_blueprint.csv for p_density")


def _block_density_matrix(
    masks: dict[str, torch.Tensor],
    n_per_bin: np.ndarray,
    *,
    block_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (nnz counts, connection density) per (src, tgt) bin."""
    b = int(n_per_bin.shape[0])
    nnz = np.full((b, b), np.nan, dtype=np.float64)
    dens = np.full((b, b), np.nan, dtype=np.float64)
    for key, m in masks.items():
        s, t = _parse_block_key(key)
        if not block_mask[s, t]:
            continue
        k = int(m.sum().item())
        if k == 0:
            nnz[s, t] = 0.0
            dens[s, t] = 0.0
            continue
        nt, ns = int(n_per_bin[t]), int(n_per_bin[s])
        area = max(nt * ns, 1)
        nnz[s, t] = float(k)
        dens[s, t] = float(k) / float(area)
    return nnz, dens


def _p_per_block(
    p_density: np.ndarray,
    masks: dict[str, torch.Tensor],
    block_mask: np.ndarray,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in masks:
        s, t = _parse_block_key(key)
        if block_mask[s, t] and int(masks[key].sum().item()) > 0:
            out[key] = float(p_density[s, t])
    return out


def _load_dense(art_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    dense_path = art_dir / "connectivity_dense.pt"
    if dense_path.is_file():
        dense = torch.load(dense_path, map_location="cpu", weights_only=True)
        m = dense["M_dense"].detach().cpu().numpy()
        return dense["W_bio"].detach().cpu().numpy(), m > 0.5
    topo = torch.load(art_dir / "topology.pt", map_location="cpu", weights_only=True)
    blocks = torch.load(art_dir / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    masks = torch.load(art_dir / "within_masks.pt", map_location="cpu", weights_only=True)
    offsets = topo["offsets"].numpy().astype(np.int64)
    m_bin = topo["M"].numpy().astype(bool)
    return _stitch_dense(blocks, masks, offsets, m_bin)


def _downsample_mask(m: np.ndarray, size: int = 128) -> np.ndarray:
    h = m.shape[0]
    if h <= size:
        return m.astype(np.float32)
    step = h // size
    out = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            sl = m[i * step : (i + 1) * step, j * step : (j + 1) * step]
            out[i, j] = float(sl.mean())
    return out


def _plot_global_connectivity(
    *,
    plots_dir: Path,
    labels: list[str],
    tau_mask: np.ndarray,
    m_brain: np.ndarray,
    m_random: np.ndarray,
    brain_bin: np.ndarray,
    random_bin: np.ndarray,
    random_dir: Path,
) -> list[str]:
    written: list[str] = []
    b = len(labels)
    short = [L.replace("_", "\n") for L in labels]

    # 07: dense mask brain vs random
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title in zip(
        axes,
        [_downsample_mask(m_brain), _downsample_mask(m_random)],
        ["Brain M_dense (512²)", "Random M_dense (512²)"],
        strict=True,
    ):
        ax.imshow(mat, aspect="equal", cmap="Greys", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Within-mask support on full H×H (downsampled)", fontsize=11)
    fig.tight_layout()
    p07 = "07_dense_mask_brain_vs_random.png"
    fig.savefig(plots_dir / p07, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(p07)

    # 08: bin nnz side by side with tau-inactive highlights
    vmax = float(max(brain_bin.max(), random_bin.max(), 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, grid, title in zip(
        axes,
        [brain_bin, random_bin],
        ["Brain: nnz per bin pair", "Random: nnz per bin pair"],
        strict=True,
    ):
        im = ax.imshow(grid, aspect="equal", cmap="YlOrRd", vmin=0, vmax=vmax)
        for t in range(b):
            for s in range(b):
                if not tau_mask[s, t] and grid[t, s] > 0:
                    ax.add_patch(
                        plt.Rectangle(
                            (s - 0.5, t - 0.5),
                            1,
                            1,
                            fill=False,
                            edgecolor="lime",
                            linewidth=1.5,
                        )
                    )
        ax.set_xticks(range(b))
        ax.set_yticks(range(b))
        ax.set_xticklabels(short, rotation=90, fontsize=5)
        ax.set_yticklabels(short, fontsize=5)
        ax.set_xlabel("source bin")
        ax.set_ylabel("target bin")
        ax.set_title(title + "\n(green box = τ-inactive, nnz>0)", fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label="nnz")
    fig.tight_layout()
    p08 = "08_bin_nnz_brain_vs_random.png"
    fig.savefig(plots_dir / p08, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(p08)

    # 09: population remap flow (brain bin → random bin)
    remap_path = random_dir / "scatter_remap.pt"
    if remap_path.is_file():
        remap = torch.load(remap_path, map_location="cpu", weights_only=True)
        flow = np.zeros((b, b), dtype=np.float64)
        for (sb, tb), (sr, tr) in zip(remap["brain_bins"], remap["random_bins"], strict=True):
            flow[int(tr), int(sr)] += 1.0
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(flow, aspect="equal", cmap="Blues")
        ax.set_xticks(range(b))
        ax.set_yticks(range(b))
        ax.set_xticklabels(short, rotation=90, fontsize=5)
        ax.set_yticklabels(short, fontsize=5)
        ax.set_xlabel("random target bin (where edge landed)")
        ax.set_ylabel("random source bin")
        ax.set_title("Edge landing count by random bin pair\n(summed over brain origins)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="count")
        fig.tight_layout()
        p09 = "09_population_remap_flow.png"
        fig.savefig(plots_dir / p09, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(p09)

        # brain→random source×target remap
        flow_bt = np.zeros((b, b), dtype=np.float64)
        for (sb, tb), (sr, tr) in zip(remap["brain_bins"], remap["random_bins"], strict=True):
            flow_bt[int(tb), int(sb)] += 1.0
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
        im0 = axes2[0].imshow(flow_bt, aspect="equal", cmap="Purples")
        axes2[0].set_title("Brain bin pairs (origin mass)", fontsize=10)
        im1 = axes2[1].imshow(flow, aspect="equal", cmap="Blues")
        axes2[1].set_title("Random bin pairs (destination mass)", fontsize=10)
        for ax in axes2:
            ax.set_xticks(range(0, b, 2))
            ax.set_yticks(range(0, b, 2))
        fig2.colorbar(im1, ax=axes2.ravel().tolist(), fraction=0.03, pad=0.02)
        fig2.suptitle("Population-level connectivity redistribution", fontsize=11)
        fig2.tight_layout()
        p09b = "09b_population_brain_vs_random_mass.png"
        fig2.savefig(plots_dir / p09b, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        written.append(p09b)

    # 10: τ-inactive bin pairs filled
    filled = []
    for t in range(b):
        for s in range(b):
            if not tau_mask[s, t] and random_bin[t, s] > 0:
                filled.append((labels[s], labels[t], float(random_bin[t, s])))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(filled))))
    if filled:
        names = [f"{a}→{b}" for a, b, _ in filled]
        vals = [v for _, _, v in filled]
        ax.barh(range(len(vals)), vals, color="teal")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=6)
        ax.set_xlabel("nnz in random artifact")
        ax.set_title(f"τ-inactive bin pairs with new connectivity ({len(filled)} pairs)")
    else:
        ax.text(0.5, 0.5, "No τ-inactive pairs with nnz>0", ha="center", va="center")
    fig.tight_layout()
    p10 = "10_tau_inactive_filled.png"
    fig.savefig(plots_dir / p10, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(p10)

    return written


def _pick_sample_blocks(
    ref_masks: dict[str, torch.Tensor], *, n: int = 6
) -> list[str]:
    scored: list[tuple[int, str]] = []
    for key, m in ref_masks.items():
        k = int(m.sum().item())
        if k > 0:
            scored.append((k, key))
    scored.sort(reverse=True)
    if len(scored) <= n:
        return [k for _, k in scored]
    # large, small, and evenly spaced by nnz
    keys = [scored[0][1], scored[-1][1]]
    mid = scored[1:-1]
    step = max(1, len(mid) // (n - 2))
    keys.extend(k for _, k in mid[::step][: n - 2])
    return keys[:n]


def run_visualize_random_matched(
    reference_dir: Path,
    random_dir: Path,
    *,
    plots_subdir: str = "plots",
) -> Path:
    reference_dir = reference_dir.resolve()
    random_dir = random_dir.resolve()
    plots_dir = random_dir / plots_subdir
    plots_dir.mkdir(parents=True, exist_ok=True)

    ref_masks, rnd_masks, ref_w, rnd_w = _load_pair(reference_dir, random_dir)
    keys = sorted(set(ref_masks.keys()) | set(rnd_masks.keys()))

    manifest = json.loads((random_dir / "manifest.json").read_text(encoding="utf-8"))
    n_per_bin = np.array(manifest["n_per_bin"], dtype=np.int64)
    offsets = np.array(manifest["offsets"], dtype=np.int64)
    labels = list(manifest.get("src_labels", [f"b{i}" for i in range(len(n_per_bin))]))
    topo = torch.load(reference_dir / "topology.pt", map_location="cpu", weights_only=True)
    tau_mask = topo["M"].numpy().astype(bool)
    num_bins = int(tau_mask.shape[0])

    _, m_brain = _load_dense(reference_dir)
    _, m_random = _load_dense(random_dir)
    brain_bin = _bin_nnz_grid(m_brain, offsets, num_bins)
    random_bin = _bin_nnz_grid(m_random, offsets, num_bins)

    # --- 1. Bin-pair nnz (global scatter redistributes mass) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    br = brain_bin.ravel()
    rr = random_bin.ravel()
    ax.scatter(br, rr, s=22, alpha=0.75, c="steelblue", edgecolors="none")
    lim = max(float(br.max()), float(rr.max()), 1.0) + 1.0
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6, label="y = x")
    ax.set_xlabel("Brain: nnz per bin pair")
    ax.set_ylabel("Random: nnz per bin pair")
    ax.set_title("Bin×bin nnz (should differ under global scatter)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_nnz_per_block_scatter.png", dpi=140)
    plt.close(fig)

    # --- 2. Nonzero weight magnitudes (global multiset preserved) ---
    ref_vals = _all_nonzero_values(ref_w)
    rnd_vals = _all_nonzero_values(rnd_w)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(
        min(ref_vals.min(), rnd_vals.min()),
        max(ref_vals.max(), rnd_vals.max()),
        50,
    )
    axes[0].hist(ref_vals, bins=bins, alpha=0.55, label="brain", color="C0", density=True)
    axes[0].hist(rnd_vals, bins=bins, alpha=0.55, label="random-matched", color="C1", density=True)
    axes[0].set_xlabel(r"$W_{\mathrm{bio}}$ at active sites")
    axes[0].set_ylabel("density")
    axes[0].set_title("Nonzero weight distribution (overlay)")
    axes[0].legend(fontsize=8)

    ref_sorted = np.sort(ref_vals)
    rnd_sorted = np.sort(rnd_vals)
  # ECDF of sorted values — identical curves if same multiset
    x = np.linspace(0, 1, len(ref_sorted))
    axes[1].plot(ref_sorted, x, label="brain (sorted)", color="C0", lw=1.5)
    axes[1].plot(rnd_sorted, x, label="random (sorted)", color="C1", lw=1.5, ls="--")
    axes[1].set_xlabel(r"$W_{\mathrm{bio}}$ at active sites")
    axes[1].set_ylabel("ECDF")
    axes[1].set_title("Sorted values (same multiset ⇒ same curve)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_w_nonzero_distribution.png", dpi=140)
    plt.close(fig)

    # --- 3. Per-block L1 mass (values redistributed across blocks) ---
    ref_mass = _block_l1_mass(ref_w, ref_masks)
    rnd_mass = _block_l1_mass(rnd_w, rnd_masks)
    active_keys = [k for k in keys if k in ref_masks and int(ref_masks[k].sum()) > 0]
    m_ref = np.array([ref_mass.get(k, 0.0) for k in active_keys])
    m_rnd = np.array([rnd_mass.get(k, 0.0) for k in active_keys])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(m_ref, m_rnd, s=20, alpha=0.75, c="darkorange", edgecolors="none")
    lim_m = max(m_ref.max(), m_rnd.max(), 1e-9) * 1.05
    ax.plot([0, lim_m], [0, lim_m], "k--", lw=1, alpha=0.6)
    ax.set_xlabel(r"Brain: $\sum |W|$ per block")
    ax.set_ylabel(r"Random: $\sum |W|$ per block")
    ax.set_title("Block L1 mass after global shuffle")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_block_l1_mass_scatter.png", dpi=140)
    plt.close(fig)

    # --- 4. Mask Jaccard overlap (how different connectivity is) ---
    jaccards = []
    for k in active_keys:
        if k not in rnd_masks:
            jaccards.append(0.0)
            continue
        jaccards.append(
            _mask_jaccard(
                ref_masks[k].detach().cpu().numpy(),
                rnd_masks[k].detach().cpu().numpy(),
            )
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(jaccards, bins=20, color="seagreen", edgecolor="white", alpha=0.85)
    ax.axvline(float(np.mean(jaccards)), color="crimson", ls="--", lw=1.5,
               label=f"mean = {np.mean(jaccards):.3f}")
    ax.set_xlabel("Jaccard(ref mask, random mask)")
    ax.set_ylabel("blocks")
    ax.set_title("Within-block connectivity overlap (lower = more reshuffled)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_mask_jaccard_histogram.png", dpi=140)
    plt.close(fig)

    # --- 5. Sample mask heatmaps ---
    sample_keys = _pick_sample_blocks(ref_masks, n=6)
    n = len(sample_keys)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.2), squeeze=False)
    for j, key in enumerate(sample_keys):
        rm = ref_masks[key].detach().cpu().numpy().astype(float)
        if key not in rnd_masks:
            continue
        zm = rnd_masks[key].detach().cpu().numpy().astype(float)
        k = int(rm.sum())
        jac = _mask_jaccard(rm.astype(bool), zm.astype(bool))
        axes[0, j].imshow(rm, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        axes[0, j].set_title(f"{key}\nbrain nnz={k}", fontsize=7)
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        axes[1, j].imshow(zm, aspect="auto", cmap="Oranges", vmin=0, vmax=1, interpolation="nearest")
        axes[1, j].set_title(f"random (J={jac:.2f})", fontsize=7)
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
    axes[0, 0].set_ylabel("brain mask", fontsize=9)
    axes[1, 0].set_ylabel("random mask", fontsize=9)
    fig.suptitle("Sample within-block connectivity patterns", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_sample_mask_heatmaps.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # --- 6. Summary panel (nnz + jaccard vs block size) ---
    areas = np.array(
        [ref_masks[k].numel() for k in active_keys],
        dtype=np.float64,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    nnz_active = np.array([int(ref_masks[k].sum()) for k in active_keys])
    axes[0].scatter(areas, nnz_active, s=16, alpha=0.6, c="steelblue")
    axes[0].set_xlabel("block size (n_tgt × n_src)")
    axes[0].set_ylabel("within-block nnz")
    axes[0].set_title("Sparsity budget per block (unchanged)")
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(nnz_active, jaccards, s=18, alpha=0.7, c="seagreen")
    axes[1].set_xlabel("within-block nnz")
    axes[1].set_ylabel("mask Jaccard")
    axes[1].set_title("Overlap vs sparsity (random positions)")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "06_sparsity_vs_jaccard.png", dpi=140)
    plt.close(fig)

    conn_figs = _plot_global_connectivity(
        plots_dir=plots_dir,
        labels=labels,
        tau_mask=tau_mask,
        m_brain=m_brain,
        m_random=m_random,
        brain_bin=brain_bin,
        random_bin=random_bin,
        random_dir=random_dir,
    )

    index = {
        "reference_artifacts": str(reference_dir),
        "random_artifacts": str(random_dir),
        "plots_dir": str(plots_dir),
        "figures": [
            "01_nnz_per_block_scatter.png",
            "02_w_nonzero_distribution.png",
            "03_block_l1_mass_scatter.png",
            "04_mask_jaccard_histogram.png",
            "05_sample_mask_heatmaps.png",
            "06_sparsity_vs_jaccard.png",
            *conn_figs,
        ],
        "connectivity": {
            "tau_active_bin_pairs": int(tau_mask.sum()),
            "tau_inactive_with_random_nnz": int((~tau_mask & (random_bin > 0)).sum()),
            "bin_nnz_max_abs_diff": float(np.max(np.abs(brain_bin - random_bin))),
        },
        "stats": {
            "n_blocks": len(keys),
            "n_blocks_with_within_nnz": len(active_keys),
            "total_within_nnz": int(m_brain.sum()),
            "mask_jaccard_mean": float(np.mean(jaccards)),
            "mask_jaccard_median": float(np.median(jaccards)),
            "mask_jaccard_min": float(np.min(jaccards)),
            "mask_jaccard_max": float(np.max(jaccards)),
            "nonzero_w_count": int(len(ref_vals)),
            "w_values_identical_multiset": bool(
                len(ref_vals) == len(rnd_vals)
                and np.allclose(np.sort(ref_vals), np.sort(rnd_vals))
            ),
        },
    }
    (plots_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    readme = plots_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                "Random-matched vs brain H512 artifact comparison",
                f"reference: {reference_dir}",
                f"random:    {random_dir}",
                "",
                "01 — bin×bin nnz scatter (brain vs random)",
                "02 — weight multiset preserved",
                "03–06 — block-level diagnostics",
                "07 — 512×512 M_dense downsampled (brain vs random)",
                "08 — 16×16 bin nnz; green = τ-inactive but nnz>0 in random",
                "09 — population remap / mass redistribution",
                "10 — τ-inactive bin pairs filled in random",
                "",
                f"mean mask Jaccard: {index['stats']['mask_jaccard_mean']:.4f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"wrote {len(index['figures'])} plots -> {plots_dir}")
    return plots_dir

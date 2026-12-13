#!/usr/bin/env python3
"""Generate all thesis figures from the H512 thesis suite (no legacy grids)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PREP = ROOT.parent / "cortical_v2_prep"
ARTIFACTS = PREP / "artifacts" / "H512_within_fixedk_pure"
sys.path.insert(0, str(SCRIPTS))
from thesis_suite_figures import MEMORIA_FIGURES  # noqa: E402


def _run(script: str) -> None:
    cmd = [sys.executable, str(SCRIPTS / script)]
    env = {**os.environ, "MPLBACKEND": "Agg"}
    print(f"\n=== {script} ===")
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def _generate_pmnist_grid() -> None:
    sys.path.insert(0, str(PREP / "src"))
    import matplotlib.pyplot as plt
    import torch

    cache_path = ARTIFACTS / "pmnist_cache_p28.pt"
    if not cache_path.is_file():
        cache_path = PREP / "artifacts" / "H512" / "pmnist_cache_p28.pt"
    if not cache_path.is_file():
        print("WARNING: pmnist cache not found; skipping digit grid")
        return

    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_u = cache["train_u"]
    train_y = cache["train_y"]
    perm = cache["perm"]

    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for i, ax in enumerate(axes.flat):
        flat = train_u[i].reshape(-1)
        img = torch.zeros(784)
        img[perm] = flat
        ax.imshow(img.view(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(int(train_y[i])), fontsize=9)
        ax.axis("off")
    fig.suptitle("Permuted MNIST examples ($p=28$)", fontsize=11)
    fig.tight_layout()
    out = ARTIFACTS / "pmnist_digit_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _generate_fashion_grid() -> None:
    sys.path.insert(0, str(PREP / "src"))
    import matplotlib.pyplot as plt
    import torch
    from cortical_v2_prep.viz import FASHION_MNIST_CLASSES, reconstruct_canonical_image

    cache_path = ARTIFACTS / "pfashion_mnist_cache_p28.pt"
    if not cache_path.is_file():
        print("WARNING: Fashion cache not found; skipping fashion grid")
        return

    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_u = cache["train_u"]
    train_y = cache["train_y"]
    perm = cache["perm"].long().view(-1)

    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    class_seen: dict[int, int] = {}
    idxs: list[int] = []
    for i, y in enumerate(train_y.tolist()):
        yi = int(y)
        if yi in class_seen:
            continue
        class_seen[yi] = i
        idxs.append(i)
        if len(idxs) == 5:
            break

    while len(idxs) < 5:
        idxs.append(len(idxs))

    for col, idx in enumerate(idxs):
        seq = train_u[idx].reshape(-1)
        yi = int(train_y[idx])
        label = FASHION_MNIST_CLASSES[yi] if 0 <= yi < len(FASHION_MNIST_CLASSES) else str(yi)
        canonical = reconstruct_canonical_image(seq, perm).view(28, 28).numpy()
        permuted = seq.view(28, 28).numpy()

        axes[0, col].imshow(permuted, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(label, fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].imshow(canonical, cmap="gray", vmin=0, vmax=1)
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("permuted", fontsize=9, rotation=90, labelpad=8)
    axes[1, 0].set_ylabel("original", fontsize=9, rotation=90, labelpad=8)
    fig.tight_layout()
    out = ARTIFACTS / "pfashion_item_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if out.is_file():
        MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
        dst = MEMORIA_FIGURES / "pfashion_item_grid.png"
        shutil.copy2(out, dst)
        print(f"Saved {out} and copied to {dst}")


def _generate_random_conn_ablation_figure() -> None:
    """Brain vs random-matched preparation: $M_dense$ and $|W_{bio}|$ (thesis §9.6)."""
    sys.path.insert(0, str(PREP / "src"))
    import matplotlib.pyplot as plt
    import numpy as np
    from cortical_v2_prep.visualize_random_matched import _downsample_mask, _load_dense

    brain_dir = PREP / "artifacts" / "H512_within_fixedk_pure"
    random_dir = PREP / "artifacts" / "H512_within_fixedk_random_matched"
    if not brain_dir.is_dir() or not random_dir.is_dir():
        print("WARNING: brain or random-matched artifact dir missing; skipping random-conn figure")
        return

    try:
        w_brain, m_brain = _load_dense(brain_dir)
        w_rand, m_rand = _load_dense(random_dir)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(
            f"WARNING: could not load connectivity artifacts ({exc}); skipping random-conn figure"
        )
        return
    nnz = int(m_brain.sum())
    assert int(m_rand.sum()) == nnz, "nnz mismatch brain vs random-matched"

    panels = (
        (_downsample_mask(m_brain), "Brain $M_{\\mathrm{dense}}$"),
        (_downsample_mask(m_rand), "Random $M_{\\mathrm{dense}}$"),
        (_downsample_mask(np.abs(w_brain) * m_brain), "Brain $|W_{\\mathrm{bio}}|$"),
        (_downsample_mask(np.abs(w_rand) * m_rand), "Random $|W_{\\mathrm{bio}}|$"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2))
    for ax, (arr, title) in zip(axes.flat, panels, strict=False):
        vmax = float(np.percentile(arr[arr > 0], 99.5)) if np.any(arr > 0) else 1.0
        im = ax.imshow(arr, aspect="equal", cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(
        f"Connectivity ablation (H=512, nnz={nnz}): same edge count, reshuffled sites/values",
        fontsize=10,
        y=1.01,
    )
    fig.tight_layout()
    out = MEMORIA_FIGURES / "random_conn_ablation_masks.png"
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _generate_prep_matrices() -> None:
    sys.path.insert(0, str(PREP / "src"))
    sys.path.insert(0, str(PREP))
    from plot_bin_mask_matrix import generate_bin_mask_matrix_plot
    from plot_sign_matrix import generate_sign_matrix_plot
    from plot_strenght_matrix import generate_strength_matrix_plot

    generate_bin_mask_matrix_plot(ARTIFACTS)
    generate_sign_matrix_plot(ARTIFACTS)
    generate_strength_matrix_plot(ARTIFACTS)
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    for src_name, dest_name in (
        ("cortical_bin_mask_matrix.png", "prep_bin_mask_matrix.png"),
        ("cortical_sign_matrix.png", "prep_sign_matrix.png"),
        ("cortical_strength_matrix.png", "prep_strength_matrix.png"),
    ):
        src = ARTIFACTS / src_name
        if src.is_file():
            dest = MEMORIA_FIGURES / dest_name
            shutil.copy2(src, dest)
            print(f"Copied {src.name} -> {dest}")


def main() -> None:
    _run("plot_artificial_results.py")
    _run("plot_biological_results.py")
    _run("plot_comparison_figures.py")
    _run("export_thesis_figures.py")
    _run("export_chapter9_analysis.py")
    _run("analyze_trainaug_gates.py")
    _generate_pmnist_grid()
    _generate_fashion_grid()
    _generate_random_conn_ablation_figure()
    _generate_prep_matrices()
    print("\nAll thesis-suite figures exported.")


if __name__ == "__main__":
    main()

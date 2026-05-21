"""MNIST download and pre-serialized p-MNIST sequence cache."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

PIXELS_PER_IMAGE = 28 * 28


def _mnist_root(cfg_root: Path) -> Path:
    env = os.environ.get("CORTICAL_V2_MNIST_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return cfg_root


def build_permutation(perm_seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(perm_seed))
    return torch.randperm(PIXELS_PER_IMAGE, generator=g)


def _flatten_sequences(
    images: torch.Tensor,
    perm: torch.Tensor,
    pixels_per_step: int,
) -> torch.Tensor:
    """images: (N, 1, 28, 28) uint8 -> (N, T, D) float32 in [0,1]."""
    p = int(pixels_per_step)
    if PIXELS_PER_IMAGE % p != 0:
        raise ValueError(f"784 must be divisible by pixels_per_step={p}")
    n = images.shape[0]
    flat = images.view(n, -1).float() / 255.0
    flat = flat[:, perm.long()]
    T = PIXELS_PER_IMAGE // p
    return flat.view(n, T, p)


def val_indices_from_train(n_train: int, n_val: int, seed: int) -> list[int]:
    n_val = min(int(n_val), int(n_train))
    g = torch.Generator()
    g.manual_seed(int(seed))
    return torch.randperm(n_train, generator=g)[:n_val].tolist()


def _load_mnist_data(cfg) -> dict[str, Any]:
    try:
        from torchvision import datasets
    except ImportError as e:
        raise ImportError("torchvision required: pip install torchvision") from e

    root = _mnist_root(cfg.mnist_root)
    root.mkdir(parents=True, exist_ok=True)
    train_ds = datasets.MNIST(root=str(root), train=True, download=True)
    test_ds = datasets.MNIST(root=str(root), train=False, download=True)
    val_idx = val_indices_from_train(len(train_ds), cfg.val_size, cfg.val_seed)
    train_mask = torch.ones(len(train_ds), dtype=torch.bool)
    train_mask[val_idx] = False
    train_keep = train_mask.nonzero(as_tuple=False).view(-1)
    return {
        "root": root,
        "train_imgs": train_ds.data.unsqueeze(1),
        "train_labels": train_ds.targets.long(),
        "test_imgs": test_ds.data.unsqueeze(1),
        "test_labels": test_ds.targets.long(),
        "val_idx": val_idx,
        "train_keep": train_keep,
    }


def _save_cache_for_p(
    cfg,
    data: dict[str, Any],
    perm: torch.Tensor,
    p: int,
) -> Path:
    p = int(p)
    if PIXELS_PER_IMAGE % p != 0:
        raise ValueError(f"784 must be divisible by pixels_per_step={p}")

    train_imgs = data["train_imgs"]
    train_labels = data["train_labels"]
    test_imgs = data["test_imgs"]
    test_labels = data["test_labels"]
    val_idx = data["val_idx"]
    train_keep = data["train_keep"]

    train_u = _flatten_sequences(train_imgs[train_keep], perm, p)
    train_y = train_labels[train_keep]
    val_u = _flatten_sequences(train_imgs[val_idx], perm, p)
    val_y = train_labels[val_idx]
    test_u = _flatten_sequences(test_imgs, perm, p)
    test_y = test_labels

    cache_path = cfg.artifacts_dir / f"pmnist_cache_p{p}.pt"
    payload: dict[str, Any] = {
        "pixels_per_step": p,
        "perm": perm,
        "train_u": train_u,
        "train_y": train_y,
        "val_u": val_u,
        "val_y": val_y,
        "test_u": test_u,
        "test_y": test_y,
        "val_indices": torch.tensor(val_idx, dtype=torch.long),
        "mnist_root": str(data["root"]),
        "perm_seed": cfg.perm_seed,
    }
    torch.save(payload, cache_path)
    print(
        f"Saved {cache_path}\n"
        f"  train {tuple(train_u.shape)} val {tuple(val_u.shape)} test {tuple(test_u.shape)}"
    )
    return cache_path


def run_build_mnist_cache(cfg, *, pixels_per_step: int | None = None) -> Path:
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    p = int(pixels_per_step if pixels_per_step is not None else cfg.pixels_per_step)
    data = _load_mnist_data(cfg)
    perm = build_permutation(cfg.perm_seed)
    perm_path = cfg.artifacts_dir / "perm_784.pt"
    torch.save({"perm": perm, "length": PIXELS_PER_IMAGE}, perm_path)
    path = _save_cache_for_p(cfg, data, perm, p)
    print(f"  perm -> {perm_path}")
    return path


def run_build_mnist_caches(cfg, pixels_per_steps: list[int]) -> list[Path]:
    """Build multiple caches sharing one MNIST load and permutation."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    data = _load_mnist_data(cfg)
    perm = build_permutation(cfg.perm_seed)
    perm_path = cfg.artifacts_dir / "perm_784.pt"
    torch.save({"perm": perm, "length": PIXELS_PER_IMAGE}, perm_path)
    paths: list[Path] = []
    for p in pixels_per_steps:
        paths.append(_save_cache_for_p(cfg, data, perm, int(p)))
    print(f"  perm -> {perm_path}")
    return paths

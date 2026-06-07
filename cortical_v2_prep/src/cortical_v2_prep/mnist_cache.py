"""MNIST / Fashion-MNIST download and pre-serialized p-sequence caches."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import torch

PIXELS_PER_IMAGE = 28 * 28
SequenceDataset = Literal["mnist", "fashion_mnist"]


def _dataset_root(cfg_root: Path, dataset: SequenceDataset) -> Path:
    if dataset == "fashion_mnist":
        env = os.environ.get("CORTICAL_V2_FASHION_ROOT", "").strip()
        if env:
            return Path(env).expanduser().resolve()
    else:
        env = os.environ.get("CORTICAL_V2_MNIST_ROOT", "").strip()
        if env:
            return Path(env).expanduser().resolve()
    return cfg_root


def cache_filename(dataset: SequenceDataset, pixels_per_step: int) -> str:
    p = int(pixels_per_step)
    if dataset == "fashion_mnist":
        return f"pfashion_mnist_cache_p{p}.pt"
    return f"pmnist_cache_p{p}.pt"


def build_permutation(perm_seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(perm_seed))
    return torch.randperm(PIXELS_PER_IMAGE, generator=g)


def load_permutation_from_file(perm_path: Path) -> torch.Tensor:
    """Load and validate a fixed 784-pixel permutation (research control)."""
    path = Path(perm_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"reuse-perm required but file not found: {path}\n"
            "Fashion-MNIST caches must reuse the MNIST perm_784.pt; "
            "do not generate a new permutation."
        )
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        if "perm" not in raw:
            raise ValueError(f"{path}: expected dict with key 'perm'")
        perm = raw["perm"]
    else:
        perm = raw
    perm = perm.detach().cpu().long().reshape(-1)
    if perm.numel() != PIXELS_PER_IMAGE:
        raise ValueError(
            f"{path}: perm length {perm.numel()} != {PIXELS_PER_IMAGE}"
        )
    if perm.unique().numel() != PIXELS_PER_IMAGE:
        raise ValueError(f"{path}: perm is not a valid permutation of 784 indices")
    return perm


def resolve_permutation(
    *,
    dataset: SequenceDataset,
    perm_seed: int,
    reuse_perm: Path | None,
    artifacts_dir: Path,
) -> torch.Tensor:
    """Resolve permutation for cache build.

    fashion_mnist: ``reuse_perm`` is mandatory and must exist (no fallback).
    mnist: use ``reuse_perm`` if given, else build from seed and write perm_784.pt.
    """
    if dataset == "fashion_mnist":
        if reuse_perm is None:
            raise ValueError(
                "fashion_mnist cache build requires --reuse-perm pointing to "
                "the canonical MNIST perm_784.pt (variable-control experiment)."
            )
        return load_permutation_from_file(reuse_perm)

    if reuse_perm is not None:
        return load_permutation_from_file(reuse_perm)

    perm = build_permutation(perm_seed)
    perm_path = artifacts_dir / "perm_784.pt"
    torch.save({"perm": perm, "length": PIXELS_PER_IMAGE}, perm_path)
    print(f"  perm -> {perm_path}")
    return perm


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
    t = PIXELS_PER_IMAGE // p
    return flat.view(n, t, p)


def val_indices_from_train(n_train: int, n_val: int, seed: int) -> list[int]:
    n_val = min(int(n_val), int(n_train))
    g = torch.Generator()
    g.manual_seed(int(seed))
    return torch.randperm(n_train, generator=g)[:n_val].tolist()


def _load_sequence_data(cfg, dataset: SequenceDataset) -> dict[str, Any]:
    try:
        from torchvision import datasets
    except ImportError as e:
        raise ImportError("torchvision required: pip install torchvision") from e

    if dataset == "fashion_mnist":
        root = _dataset_root(cfg.mnist_root.parent / "fashion_mnist", dataset)
        root.mkdir(parents=True, exist_ok=True)
        train_ds = datasets.FashionMNIST(root=str(root), train=True, download=True)
        test_ds = datasets.FashionMNIST(root=str(root), train=False, download=True)
    else:
        root = _dataset_root(cfg.mnist_root, dataset)
        root.mkdir(parents=True, exist_ok=True)
        train_ds = datasets.MNIST(root=str(root), train=True, download=True)
        test_ds = datasets.MNIST(root=str(root), train=False, download=True)

    val_idx = val_indices_from_train(len(train_ds), cfg.val_size, cfg.val_seed)
    train_mask = torch.ones(len(train_ds), dtype=torch.bool)
    train_mask[val_idx] = False
    train_keep = train_mask.nonzero(as_tuple=False).view(-1)
    return {
        "dataset": dataset,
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
    *,
    dataset: SequenceDataset,
    perm_source: str,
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

    cache_path = cfg.artifacts_dir / cache_filename(dataset, p)
    payload: dict[str, Any] = {
        "dataset": dataset,
        "pixels_per_step": p,
        "perm": perm,
        "train_u": train_u,
        "train_y": train_y,
        "val_u": val_u,
        "val_y": val_y,
        "test_u": test_u,
        "test_y": test_y,
        "val_indices": torch.tensor(val_idx, dtype=torch.long),
        "data_root": str(data["root"]),
        "perm_seed": cfg.perm_seed,
        "perm_source": perm_source,
        "val_size": int(cfg.val_size),
        "val_seed": int(cfg.val_seed),
    }
    if dataset == "mnist":
        payload["mnist_root"] = str(data["root"])
    torch.save(payload, cache_path)
    print(
        f"Saved {cache_path} [{dataset}]\n"
        f"  train {tuple(train_u.shape)} val {tuple(val_u.shape)} test {tuple(test_u.shape)}\n"
        f"  perm_source: {perm_source}"
    )
    return cache_path


def run_build_sequence_cache(
    cfg,
    *,
    dataset: SequenceDataset = "mnist",
    pixels_per_step: int | None = None,
    reuse_perm: Path | None = None,
) -> Path:
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    p = int(pixels_per_step if pixels_per_step is not None else cfg.pixels_per_step)

    if dataset == "fashion_mnist" and reuse_perm is None:
        raise ValueError(
            "fashion_mnist requires --reuse-perm (canonical MNIST perm_784.pt)."
        )

    perm_source = str(reuse_perm.resolve()) if reuse_perm is not None else "perm_seed"
    perm = resolve_permutation(
        dataset=dataset,
        perm_seed=cfg.perm_seed,
        reuse_perm=reuse_perm,
        artifacts_dir=cfg.artifacts_dir,
    )

    data = _load_sequence_data(cfg, dataset)
    return _save_cache_for_p(
        cfg, data, perm, p, dataset=dataset, perm_source=perm_source
    )


def run_build_sequence_caches(
    cfg,
    pixels_per_steps: list[int],
    *,
    dataset: SequenceDataset = "mnist",
    reuse_perm: Path | None = None,
) -> list[Path]:
    if dataset == "fashion_mnist" and reuse_perm is None:
        raise ValueError(
            "fashion_mnist requires --reuse-perm (canonical MNIST perm_784.pt)."
        )

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    perm_source = str(reuse_perm.resolve()) if reuse_perm is not None else "perm_seed"
    perm = resolve_permutation(
        dataset=dataset,
        perm_seed=cfg.perm_seed,
        reuse_perm=reuse_perm,
        artifacts_dir=cfg.artifacts_dir,
    )
    data = _load_sequence_data(cfg, dataset)
    paths: list[Path] = []
    for p in pixels_per_steps:
        paths.append(
            _save_cache_for_p(
                cfg, data, perm, int(p), dataset=dataset, perm_source=perm_source
            )
        )
    return paths


# Backward-compatible aliases
def run_build_mnist_cache(cfg, *, pixels_per_step: int | None = None) -> Path:
    return run_build_sequence_cache(cfg, dataset="mnist", pixels_per_step=pixels_per_step)


def run_build_mnist_caches(cfg, pixels_per_steps: list[int]) -> list[Path]:
    return run_build_sequence_caches(cfg, pixels_per_steps, dataset="mnist")

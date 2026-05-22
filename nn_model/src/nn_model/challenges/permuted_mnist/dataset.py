"""MNIST loading, fixed global pixel permutation, and sequence batches."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset, Subset

PIXELS_PER_IMAGE = 28 * 28


def default_mnist_root() -> Path:
    env = os.environ.get("PARTI_MNIST_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "data" / "mnist"


def require_torchvision():
    try:
        import torchvision  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "p-MNIST requires torchvision. Install with: "
            "conda install torchvision -c pytorch  OR  pip install torchvision"
        ) from e


def build_permutation(
    perm_seed: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(perm_seed))
    perm = torch.randperm(PIXELS_PER_IMAGE, generator=g)
    if device is not None:
        perm = perm.to(device)
    return perm


def save_permutation(perm: torch.Tensor, path: Path) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"perm": perm.cpu().long(), "length": int(perm.numel())}, path)


def load_permutation(path: Path) -> torch.Tensor:
    obj = torch.load(path.expanduser().resolve(), map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "perm" in obj:
        return obj["perm"].long()
    return obj.long()


def val_indices_from_train(
    n_train: int,
    n_val: int,
    seed: int,
) -> list[int]:
    """Deterministic val subset indices into the MNIST train split."""
    n_val = min(int(n_val), int(n_train))
    g = torch.Generator()
    g.manual_seed(int(seed))
    perm = torch.randperm(n_train, generator=g)
    return perm[:n_val].tolist()


@dataclass(frozen=True)
class PMNISTBatch:
    u: torch.Tensor
    labels: torch.Tensor


class PermutedMNISTDataset(Dataset):
    """One sample: causal sequence ``(T, D)`` and digit label."""

    def __init__(
        self,
        mnist_split,
        perm: torch.Tensor,
        *,
        pixels_per_step: int = 1,
    ) -> None:
        if PIXELS_PER_IMAGE % int(pixels_per_step) != 0:
            raise ValueError(f"784 must be divisible by pixels_per_step, got {pixels_per_step}")
        self.mnist = mnist_split
        self.perm = perm.long().cpu()
        self.pixels_per_step = int(pixels_per_step)
        self.seq_len = PIXELS_PER_IMAGE // self.pixels_per_step
        self.input_dim = self.pixels_per_step

    def __len__(self) -> int:
        return len(self.mnist)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.mnist[idx]
        flat = img.view(-1)[self.perm]
        if self.pixels_per_step == 1:
            u = flat.view(self.seq_len, 1)
        else:
            u = flat.view(self.seq_len, self.pixels_per_step)
        return u, int(label)


def collate_pmnist(batch: list[tuple[torch.Tensor, int]]) -> PMNISTBatch:
    us = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return PMNISTBatch(u=us, labels=labels)


def get_mnist_splits(
    root: Path | None = None,
    *,
    download: bool = True,
):
    require_torchvision()
    from torchvision import datasets
    from torchvision.transforms import ToTensor

    root = (root or default_mnist_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tfm = ToTensor()
    train = datasets.MNIST(str(root), train=True, download=download, transform=tfm)
    test = datasets.MNIST(str(root), train=False, download=download, transform=tfm)
    return train, test


def make_dataloaders(
    *,
    root: Path | None = None,
    perm: torch.Tensor,
    pixels_per_step: int = 1,
    batch_size: int = 32,
    val_size: int = 5000,
    val_seed: int = 42,
    max_val_samples: int | None = None,
    num_workers: int = 0,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_full, test_ds = get_mnist_splits(root=root, download=download)
    val_n = int(val_size)
    if max_val_samples is not None:
        val_n = min(val_n, int(max_val_samples))
    val_idx = val_indices_from_train(len(train_full), val_n, val_seed)
    train_idx = [i for i in range(len(train_full)) if i not in set(val_idx)]

    train_ds = PermutedMNISTDataset(
        Subset(train_full, train_idx),
        perm,
        pixels_per_step=pixels_per_step,
    )
    val_ds = PermutedMNISTDataset(
        Subset(train_full, val_idx),
        perm,
        pixels_per_step=pixels_per_step,
    )
    test_pmnist = PermutedMNISTDataset(
        test_ds,
        perm,
        pixels_per_step=pixels_per_step,
    )

    kw = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        collate_fn=collate_pmnist,
        pin_memory=torch.cuda.is_available(),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_pmnist, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


def flatten_permuted_batch(batch: PMNISTBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten sequences to ``(B, 784)`` for non-temporal baselines (Gate G0)."""
    b, t, d = batch.u.shape
    flat = batch.u.reshape(b, t * d)
    return flat, batch.labels


def iter_flat_features(
    loader: DataLoader,
    *,
    max_batches: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        yield flatten_permuted_batch(batch)

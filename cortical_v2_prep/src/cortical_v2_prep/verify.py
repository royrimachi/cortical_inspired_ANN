"""Verification CLI: topology, signs, MNIST cache, G0 subsample."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from cortical_v2_prep.config import PrepConfig
from cortical_v2_prep.review import generate_review


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_topology(cfg: PrepConfig, lines: list[str]) -> None:
    art = cfg.artifacts_dir
    manifest = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
    topo1 = torch.load(art / "topology.pt", map_location="cpu", weights_only=True)
    topo2 = torch.load(art / "topology.pt", map_location="cpu", weights_only=True)
    blocks1 = torch.load(art / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    blocks2 = torch.load(art / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
    within_path = art / "within_masks.pt"
    within = (
        torch.load(within_path, map_location="cpu", weights_only=True) if within_path.is_file() else None
    )

    tensor_keys = ("n_per_bin", "offsets", "M", "dale_sign", "N_raw")
    for k in tensor_keys:
        if not torch.equal(topo1[k], topo2[k]):
            raise AssertionError(f"topology reload mismatch on {k}")
    if topo1["src_labels"] != topo2["src_labels"]:
        raise AssertionError("src_labels reload mismatch")
    for k in blocks1:
        if not torch.allclose(blocks1[k], blocks2[k]):
            raise AssertionError(f"w_bio reload mismatch on {k}")
    if within is not None:
        for k, v in within.items():
            if not torch.equal(v, v.bool()):
                raise AssertionError(f"within mask {k} must be boolean")

    n = topo1["n_per_bin"].numpy()
    M = topo1["M"].numpy()
    dale = topo1["dale_sign"].numpy()
    offsets = topo1["offsets"].numpy()
    H = int(n.sum())
    if H != cfg.H_ceiling:
        raise AssertionError(f"sum(n_b)={H} != H_ceiling={cfg.H_ceiling}")
    if int(offsets[-1]) != H:
        raise AssertionError("offsets[-1] != H")

    violations = 0
    for key, W in blocks1.items():
        parts = key.split("_")
        s, t = int(parts[1]), int(parts[3])
        if not M[s, t]:
            raise AssertionError(f"block {key} active but M[s,t]=False")
        nt, ns = int(n[t]), int(n[s])
        if tuple(W.shape) != (nt, ns):
            raise AssertionError(f"{key} shape {tuple(W.shape)} != ({nt},{ns})")
        if within is not None:
            wm = within.get(key)
            if wm is None:
                raise AssertionError(f"missing within mask for active block {key}")
            if tuple(wm.shape) != (nt, ns):
                raise AssertionError(f"{key} within shape {tuple(wm.shape)} != ({nt},{ns})")
            if manifest.get("within_block_enforce_min_per_row_col", False):
                if int((wm.sum(dim=1) == 0).sum().item()) > 0:
                    raise AssertionError(f"{key} has zero rows in within mask")
                if int((wm.sum(dim=0) == 0).sum().item()) > 0:
                    raise AssertionError(f"{key} has zero cols in within mask")
        sigma_s = float(dale[s])
        nz = W != 0
        if int(nz.sum().item()) > 0:
            if sigma_s > 0:
                if float((W[nz] > 0).float().mean()) < 0.5:
                    violations += 1
            else:
                if float((W[nz] < 0).float().mean()) < 0.5:
                    violations += 1

    if violations:
        raise AssertionError(f"W_bio sign violations: {violations}")

    # column convention smoke
    key = next(iter(blocks1))
    W = blocks1[key]
    h = torch.randn(W.shape[1], 1)
    z = W @ h
    if z.shape != (W.shape[0], 1):
        raise AssertionError("column multiply shape failed")

    csv_hash = _sha256_file(cfg.blueprint_csv)
    if csv_hash != manifest["csv_sha256"]:
        raise AssertionError("CSV SHA256 drifted since extract")

    lines.append(f"topology OK: H={H} blocks={len(blocks1)} sign_violations=0")
    if within is not None:
        within_nnz = int(sum(int(v.sum().item()) for v in within.values()))
        lines.append(f"within masks OK: blocks={len(within)} nnz={within_nnz}")
    lines.append(f"reload determinism OK; csv_sha256 match")


def _check_single_mnist_cache(path: Path, lines: list[str]) -> dict[str, Any]:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    p = int(cache["pixels_per_step"])
    train_u = cache["train_u"]
    T = 784 // p
    if train_u.shape[1:] != (T, p):
        raise AssertionError(f"{path.name} train_u shape {train_u.shape} != (N,{T},{p})")
    batch = train_u[:32]
    assert batch.shape[0] == 32
    lines.append(
        f"MNIST cache OK [{path.name}]: train {tuple(train_u.shape)} "
        f"val {tuple(cache['val_u'].shape)} T={T} D={p}"
    )
    return cache


def _check_mnist_cache(cfg: PrepConfig, lines: list[str]) -> None:
    art = cfg.artifacts_dir
    paths = sorted(art.glob("pmnist_cache_p*.pt"))
    if not paths:
        raise FileNotFoundError(
            f"no pmnist_cache_p*.pt in {art}; run build_mnist_cache --all-chunks"
        )
    first_cache = None
    for path in paths:
        cache = _check_single_mnist_cache(path, lines)
        if first_cache is None:
            first_cache = cache
    if first_cache is not None:
        _plot_mnist_visuals(cfg, first_cache)


def _plot_mnist_visuals(cfg: PrepConfig, cache: dict[str, Any]) -> None:
    art = cfg.artifacts_dir
    train_u = cache["train_u"]
    train_y = cache["train_y"]
    p = int(cache["pixels_per_step"])
    perm = cache["perm"]

    fig, axes = plt.subplots(8, 8, figsize=(6, 6))
    for i, ax in enumerate(axes.flat):
        seq = train_u[i]
        flat = seq.reshape(-1)
        img = torch.zeros(784)
        img[perm] = flat
        ax.imshow(img.view(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(int(train_y[i])), fontsize=7)
        ax.axis("off")
    fig.suptitle("p-MNIST samples (unpermute for display)")
    fig.tight_layout()
    fig.savefig(art / "pmnist_digit_grid.png", dpi=100)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 4, figsize=(8, 2))
    for j in range(4):
        seq = train_u[j]
        raster = seq.reshape(-1).numpy()
        ax2[j].plot(raster)
        ax2[j].set_title(f"digit {int(train_y[j])}")
    fig2.tight_layout()
    fig2.savefig(art / "pmnist_raster_examples.png", dpi=100)
    plt.close(fig2)


def _check_g0(cfg: PrepConfig, lines: list[str]) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    art = cfg.artifacts_dir
    for prefer in (16, cfg.pixels_per_step, 4, 28):
        candidate = art / f"pmnist_cache_p{prefer}.pt"
        if candidate.is_file():
            cache_path = candidate
            break
    else:
        cache_path = next(art.glob("pmnist_cache_p*.pt"))
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_u = cache["train_u"].numpy()
    train_y = cache["train_y"].numpy()
    val_u = cache["val_u"].numpy()
    val_y = cache["val_y"].numpy()

    n = min(cfg.g0_n_samples, len(train_u))
    rng = np.random.default_rng(cfg.g0_seed)
    idx = rng.choice(len(train_u), size=n, replace=False)
    X_train = train_u[idx].reshape(n, -1)
    y_train = train_y[idx]

    nv = min(cfg.g0_val_samples, len(val_u))
    X_val = val_u[:nv].reshape(nv, -1)
    y_val = val_y[:nv]

    clf = LogisticRegression(max_iter=200, solver="lbfgs")
    clf.fit(X_train, y_train)
    acc = float(accuracy_score(y_val, clf.predict(X_val)))
    lines.append(f"G0 sklearn: train_n={n} val_n={nv} acc={acc:.4f} (threshold>{cfg.g0_acc_threshold})")
    lines.append(
        "G0_INTERPRETATION: non-temporal ceiling on flattened permuted pixels; "
        "permutation-invariant linear readout."
    )
    if acc < cfg.g0_acc_threshold:
        raise AssertionError(f"G0 acc {acc:.4f} < {cfg.g0_acc_threshold}")


def run_verify(cfg: PrepConfig) -> list[str]:
    lines: list[str] = ["# verify run"]
    _check_topology(cfg, lines)
    _check_mnist_cache(cfg, lines)
    _check_g0(cfg, lines)
    for ln in lines:
        print(ln)
    generate_review(cfg, verify_lines=lines)
    return lines

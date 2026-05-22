"""Sanity gates for p-MNIST: permutation, Gate G0 (sklearn), single-batch overfit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nn_model.challenges.permuted_mnist.dataset import (
    build_permutation,
    collate_pmnist,
    flatten_permuted_batch,
    iter_flat_features,
    make_dataloaders,
)
from nn_model.challenges.training import accuracy_from_logits
from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel
from nn_model.challenges.training import apply_plasticity_stage


G0_INTERPRETATION = (
    "Gate G0 (sklearn logistic): permuting pixel order does not change a flat classifier's "
    "accuracy because logistic regression uses all 784 features jointly with no spatial or "
    "temporal structure. High val accuracy (>85%) on permuted pixels only confirms the data "
    "pipeline; the RNN must match or beat this score while processing pixels causally, one "
    "(or few) timestep(s) at a time."
)


def check_permutation_reproducible(perm_seed: int) -> bool:
    p1 = build_permutation(perm_seed)
    p2 = build_permutation(perm_seed)
    return bool(torch.equal(p1, p2))


def sklearn_logistic_baseline(
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    max_train_batches: int = 50,
    max_val_batches: int | None = 20,
    C: float = 1.0,
    max_iter: int = 200,
) -> tuple[float, str]:
    """Gate G0: non-temporal logistic regression on flattened permuted pixels."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        raise ImportError("Gate G0 requires scikit-learn: pip install scikit-learn") from e

    x_tr_list, y_tr_list = [], []
    for xb, yb in iter_flat_features(train_loader, max_batches=max_train_batches):
        x_tr_list.append(xb.numpy())
        y_tr_list.append(yb.numpy())
    x_tr = np.concatenate(x_tr_list, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)

    x_va_list, y_va_list = [], []
    for xb, yb in iter_flat_features(val_loader, max_batches=max_val_batches):
        x_va_list.append(xb.numpy())
        y_va_list.append(yb.numpy())
    x_va = np.concatenate(x_va_list, axis=0)
    y_va = np.concatenate(y_va_list, axis=0)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)

    # sklearn>=1.8 removed ``multi_class``; lbfgs uses multinomial multiclass by default.
    clf = LogisticRegression(
        C=float(C),
        max_iter=int(max_iter),
        solver="lbfgs",
    )
    clf.fit(x_tr_s, y_tr)
    acc = float(clf.score(x_va_s, y_va))
    return acc, G0_INTERPRETATION


def overfit_single_batch(
    model: PMNISTBioTaskModel,
    u: torch.Tensor,
    labels: torch.Tensor,
    *,
    steps: int = 300,
    lr: float = 1e-2,
    h0_std: float = 0.0,
) -> tuple[float, list[float]]:
    """Memorize one fixed batch (sanity for RNN + readout)."""
    import torch.nn as nn
    from torch.optim import Adam

    from nn_model.challenges.training import pmnist_param_groups

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    u = u.to(device=device, dtype=dtype)
    labels = labels.to(device=device)
    apply_plasticity_stage(model, "full")
    model.train()
    opt = Adam(pmnist_param_groups(model, lr=float(lr)))
    ce = nn.CrossEntropyLoss()
    acc_trace: list[float] = []
    b = u.shape[0]
    for _ in range(int(steps)):
        h0 = model.make_initial_state(b, device=device, dtype=dtype, h0_std=float(h0_std))
        opt.zero_grad(set_to_none=True)
        logits = model(u, h0)
        loss = ce(logits, labels)
        loss.backward()
        opt.step()
        acc_trace.append(accuracy_from_logits(logits, labels))
    return acc_trace[-1], acc_trace


def run_gate_g0(
    *,
    perm_seed: int = 0,
    mnist_root: Path | None = None,
    val_size: int = 5000,
    batch_size: int = 128,
    max_train_batches: int = 50,
) -> dict:
    perm = build_permutation(perm_seed)
    train_loader, val_loader, _ = make_dataloaders(
        root=mnist_root,
        perm=perm,
        batch_size=batch_size,
        val_size=val_size,
        download=True,
    )
    acc, note = sklearn_logistic_baseline(
        train_loader, val_loader, max_train_batches=max_train_batches
    )
    passed = acc >= 0.85
    return {"gate": "G0", "val_acc": acc, "passed": passed, "note": note}

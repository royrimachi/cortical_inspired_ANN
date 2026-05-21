"""Sanity checks: stimulus-only baseline and single-batch overfit."""

from __future__ import annotations

import torch

from nn_model.challenges.training import accuracy_from_logits, set_rnn_trainable
from nn_model.challenges.whisker_frequency.dataset import sample_train_batch
from nn_model.challenges.whisker_frequency.model import BioTaskModel
from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator


@torch.no_grad()
def stimulus_only_accuracy(
    gen: StimulusGenerator,
    *,
    n_trials: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    """Classify by per-trial spike count with class-conditional midpoint threshold (G0 gate)."""
    labels = torch.randint(0, 2, (int(n_trials),), generator=torch.Generator().manual_seed(int(seed)))
    u = gen.sample_batch(labels, base_seed=int(seed) + 7, device=device, dtype=dtype)
    counts = u.sum(dim=(1, 2))
    labels_d = labels.to(device=device)
    c0 = counts[labels_d == 0]
    c1 = counts[labels_d == 1]
    if c0.numel() == 0 or c1.numel() == 0:
        mid_count = counts.median()
    else:
        mid_count = 0.5 * (c0.mean() + c1.mean())
    pred = (counts >= mid_count).long()
    return float((pred == labels_d).float().mean().item())


def overfit_single_batch(
    model: BioTaskModel,
    gen: StimulusGenerator,
    *,
    u: torch.Tensor,
    labels: torch.Tensor,
    max_steps: int,
    lr: float,
    readout_only: bool,
    h0_std: float,
    device: torch.device,
    dtype: torch.dtype,
    target_acc: float = 0.95,
    log_every: int = 50,
    grad_clip: float = 1.0,
) -> tuple[bool, float, int]:
    """Train on one fixed batch until ``target_acc`` or ``max_steps``. Returns (ok, acc, steps)."""
    import torch.nn as nn
    from torch.optim import Adam

    _ = gen  # kept for API symmetry with callers that pass StimulusGenerator
    set_rnn_trainable(model.rnn, not readout_only)
    model.train()
    opt = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=float(lr))
    ce = nn.CrossEntropyLoss()
    b = u.shape[0]
    acc = 0.0
    loss_val = 0.0
    log_n = max(1, int(log_every))
    for step in range(int(max_steps)):
        h0 = torch.randn(b, model.rnn.linear.n_total, device=device, dtype=dtype) * float(h0_std)
        opt.zero_grad(set_to_none=True)
        logits = model(u, h0)
        loss = ce(logits, labels)
        loss.backward()
        if float(grad_clip) > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        opt.step()
        loss_val = float(loss.item())
        acc = accuracy_from_logits(logits.detach(), labels)
        if (step + 1) % log_n == 0 or step == 0:
            print(f"  step {step + 1}: loss={loss_val:.4f} acc={acc:.3f}")
        if acc >= float(target_acc):
            return True, acc, step + 1
    return acc >= float(target_acc), acc, int(max_steps)


def make_fixed_batch(
    gen: StimulusGenerator,
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sample_train_batch(gen, batch_size=batch_size, base_seed=int(seed), device=device, dtype=dtype)

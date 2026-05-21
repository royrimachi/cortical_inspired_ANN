"""Fixed validation set and train batch sampling for whisker-frequency challenge."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator


@dataclass(frozen=True)
class FixedTrialSet:
    """Materialized trials for deterministic evaluation."""

    u: torch.Tensor  # (N, T, 1)
    labels: torch.Tensor  # (N,) int64


def build_fixed_val_set(
    gen: StimulusGenerator,
    *,
    n_trials: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> FixedTrialSet:
    """Build ``n_trials`` trials with balanced random labels (fixed seeds)."""
    n = int(n_trials)
    labels = torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(int(seed)))
    u = gen.sample_batch(labels, base_seed=int(seed) + 1_000_003, device=device, dtype=dtype)
    return FixedTrialSet(u=u, labels=labels.to(device=device, dtype=torch.long))


def sample_train_batch(
    gen: StimulusGenerator,
    *,
    batch_size: int,
    base_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random labels and Poisson stimuli for one training minibatch."""
    labels = torch.randint(0, 2, (int(batch_size),), device=device, dtype=torch.long)
    u = gen.sample_batch(labels, base_seed=int(base_seed), device=device, dtype=dtype)
    return u, labels

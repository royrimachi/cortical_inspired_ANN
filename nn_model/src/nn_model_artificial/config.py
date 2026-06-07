"""Configuration for artificial p-MNIST runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nn_model.input_augment import TrainAugmentSpec


@dataclass(frozen=True)
class ArtificialModelConfig:
    input_dim: int = 16
    hidden_size: int = 364
    num_classes: int = 10
    cache_path: Path | None = None
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip_max: float = 0.0
    batch_size: int = 64
    epochs: int = 50
    num_workers: int = 0

    def resolve_cache_path(self) -> Path:
        if self.cache_path is None:
            raise ValueError("cache_path not set")
        return Path(self.cache_path).expanduser().resolve()


@dataclass(frozen=True)
class RunSpec:
    run_id: str = "artificial"
    pixels_per_step: int = 16
    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 64
    weight_decay: float = 0.01
    grad_clip_max: float = 0.0
    seed: int = 0
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    log_every_batches: int = 50
    output_dir: Path | None = None
    run_name: str | None = None
    reference_run_dir: Path | None = None
    target_trainable: int | None = None
    early_stop_patience: int = 20
    early_stop_min_epochs: int = 25
    safety_memorization_train_acc: float = 0.98
    safety_memorization_gap: float = 0.12
    safety_val_collapse_acc: float = 0.12
    safety_val_collapse_after_epoch: int = 10
    train_augment: TrainAugmentSpec | None = None

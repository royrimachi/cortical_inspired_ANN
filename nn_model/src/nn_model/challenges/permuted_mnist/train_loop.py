"""Training entrypoints and config for permuted MNIST."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from nn_model.challenges.permuted_mnist.dynamics import apply_dynamics_preset
from nn_model.challenges.permuted_mnist.model import WeightMode, build_pmnist_task_model
from nn_model.challenges.permuted_mnist.trainer import PMNISTTrainer
from nn_model.challenges.whisker_frequency.model import ReadoutPool

PlasticityMode = Literal["full_from_start", "thalamus_then_recurrence"]


@dataclass
class PMNISTTrainConfig:
    csv_path: Path
    output_dir: Path
    mnist_root: Path | None = None
    batch_size: int = 32
    val_size: int = 5000
    val_seed: int = 42
    stage1_epochs: int = 0
    stage2_epochs: int = 20
    plasticity_mode: PlasticityMode = "thalamus_then_recurrence"
    lr: float = 1e-3
    lr_blocks_scale: float = 0.3
    seed: int = 0
    perm_seed: int = 0
    h0_std: float = 0.0
    device: str | None = None
    grad_clip: float = 1.0
    early_stop_patience: int = 10
    num_workers: int = 0
    download_mnist: bool = True
    max_test_batches: int | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    max_val_samples: int | None = None
    val_every: int = 1
    compile_model: bool = False
    pixels_per_step: int = 1
    input_scale: float = 0.1
    learnable_input_gain: bool = True
    dynamics_preset: str | None = "pmnist_learning"
    tau_config: Path | None = None
    readout_pool: ReadoutPool = "last"
    pool_ms: int = 50
    tau: float = 0.01
    n_per_bin: int = 50
    n_per_bin_mode: str = "uniform"
    lambda_scale: float = 0.05
    n_min: int = 2
    max_total_neurons: int = 2000
    spatial_lambda: float = 250.0
    global_gain: float = 0.8
    inh_gain: float = 2.0
    leak_enabled: bool = False
    dt_ms: float = 1.0
    synapse_mult_cap: float = 1000.0
    init_legacy: bool = False
    fan_in_normalize: bool = True
    presynaptic_shuffle_seed: int | None = None
    secondary_input_scale: float = 0.125
    input_bin: int = 4
    secondary_input_bin: int = 8
    readout_bin: int = 8
    weight_mode: WeightMode = "conductance"


def apply_config_dynamics_preset(cfg: PMNISTTrainConfig) -> PMNISTTrainConfig:
    if not cfg.dynamics_preset:
        return cfg
    p = apply_dynamics_preset(cfg.dynamics_preset)
    cfg.global_gain = p.global_gain
    cfg.inh_gain = p.inh_gain
    cfg.input_scale = p.input_scale
    return cfg


def train_permuted_mnist(cfg: PMNISTTrainConfig) -> dict[str, Any]:
    cfg = apply_config_dynamics_preset(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_pmnist_task_model(
        cfg.csv_path,
        tau=float(cfg.tau),
        n_per_bin=int(cfg.n_per_bin),
        n_per_bin_mode=str(cfg.n_per_bin_mode),
        lambda_scale=float(cfg.lambda_scale),
        n_min=int(cfg.n_min),
        max_total_neurons=int(cfg.max_total_neurons),
        spatial_lambda=float(cfg.spatial_lambda),
        global_gain=float(cfg.global_gain),
        inh_gain=float(cfg.inh_gain),
        leak_enabled=bool(cfg.leak_enabled),
        dt_ms=float(cfg.dt_ms),
        synapse_mult_cap=float(cfg.synapse_mult_cap),
        init_legacy=bool(cfg.init_legacy),
        fan_in_normalize=bool(cfg.fan_in_normalize),
        presynaptic_shuffle_seed=cfg.presynaptic_shuffle_seed,
        secondary_input_scale=float(cfg.secondary_input_scale),
        input_bin=int(cfg.input_bin),
        secondary_input_bin=int(cfg.secondary_input_bin),
        readout_bin=int(cfg.readout_bin),
        seed=int(cfg.seed),
        tau_config=cfg.tau_config,
        pixels_per_step=int(cfg.pixels_per_step),
        input_scale=float(cfg.input_scale),
        learnable_input_gain=bool(cfg.learnable_input_gain),
        gamma_in_init=float(cfg.input_scale),
        readout_pool=cfg.readout_pool,
        pool_ms=int(cfg.pool_ms),
        weight_mode=cfg.weight_mode,
    )
    if cfg.compile_model:
        try:
            model = torch.compile(model)  # type: ignore[assignment]
            print("torch.compile enabled on PMNISTBioTaskModel")
        except Exception as e:
            print(f"torch.compile skipped: {e}")

    trainer = PMNISTTrainer(cfg, model)
    return trainer.train()


from nn_model.challenges import registry as _challenge_registry

_challenge_registry.register("permuted_mnist", train_permuted_mnist)

__all__ = ["PMNISTTrainConfig", "train_permuted_mnist", "build_pmnist_task_model", "apply_config_dynamics_preset"]

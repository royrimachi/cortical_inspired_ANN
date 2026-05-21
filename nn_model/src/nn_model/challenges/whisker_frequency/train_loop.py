"""Training loop, psychometric sweep, and CSV logging for whisker-frequency challenge."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from nn_model.challenges.whisker_frequency.model import BioTaskModel, ReadoutPool
from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator
from nn_model.challenges.whisker_frequency.trainer import TrainHistory, WhiskerTrainer
from nn_model.challenges.training import accuracy_from_logits
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint
from nn_model.tau_config import resolve_tau_ms, tau_summary_line


@dataclass
class WhiskerTrainConfig:
    csv_path: Path
    output_dir: Path
    batch_size: int = 32
    batches_per_epoch: int = 64
    val_trials: int = 100
    stage1_epochs: int = 30
    stage2_epochs: int = 20
    lr: float = 1e-3
    seed: int = 0
    h0_std: float = 1e-2
    device: str | None = None
    grad_clip: float = 1.0
    early_stop_patience: int = 15
    tau_config: Path | None = None
    readout_pool: ReadoutPool = "mean_full"
    pool_ms: int = 50
    # RNN factory
    tau: float = 0.01
    n_per_bin: int = 50
    n_per_bin_mode: str = "uniform"
    lambda_scale: float = 0.05
    n_min: int = 2
    max_total_neurons: int = 2000
    spatial_lambda: float = 250.0
    global_gain: float = 0.1
    inh_gain: float = 40.0
    leak_enabled: bool = True
    dt_ms: float = 1.0
    synapse_mult_cap: float = 1000.0
    init_legacy: bool = False
    fan_in_normalize: bool = True
    presynaptic_shuffle_seed: int | None = None
    secondary_input_scale: float = 0.125
    input_bin: int = 4
    secondary_input_bin: int = 8
    readout_bin: int = 8
    hz_low: float = 20.0
    hz_high: float = 40.0
    steps: int = 100


def build_bio_task_model(cfg: WhiskerTrainConfig) -> BioTaskModel:
    torch.manual_seed(int(cfg.seed))
    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=cfg.tau_config,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    if cfg.leak_enabled:
        print(
            tau_summary_line(
                tau_config=cfg.tau_config,
                tau_pc_ms=tau_pc,
                tau_pv_ms=tau_pv,
                tau_sst_ms=tau_sst,
                tau_vip_ms=tau_vip,
            )
        )
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        cfg.csv_path,
        tau=float(cfg.tau),
        n_per_bin=int(cfg.n_per_bin),
        n_per_bin_mode=str(cfg.n_per_bin_mode),
        lambda_scale=float(cfg.lambda_scale),
        n_min=int(cfg.n_min),
        max_total_neurons=int(cfg.max_total_neurons),
        spatial_lambda=float(cfg.spatial_lambda),
        input_bin=int(cfg.input_bin),
        readout_bin=int(cfg.readout_bin),
        activation="tanh",
        global_gain=float(cfg.global_gain),
        fan_in_normalize=bool(cfg.fan_in_normalize),
        verbose_linear=False,
        seed=int(cfg.seed),
        inh_gain=float(cfg.inh_gain),
        leak_enabled=bool(cfg.leak_enabled),
        dt_ms=float(cfg.dt_ms),
        tau_m_pc_ms=tau_pc,
        tau_m_pv_ms=tau_pv,
        tau_m_sst_ms=tau_sst,
        tau_m_vip_ms=tau_vip,
        init_legacy=bool(cfg.init_legacy),
        synapse_mult_cap=float(cfg.synapse_mult_cap),
        secondary_input_bin=int(cfg.secondary_input_bin),
        secondary_input_scale=float(cfg.secondary_input_scale),
        presynaptic_shuffle_seed=cfg.presynaptic_shuffle_seed,
    )
    lin = rnn.linear
    n_active = int(lin.mask_st.sum().item())
    print(
        f"BioTaskModel: n_total={lin.n_total} num_bins={lin.num_bins} "
        f"active_blocks={n_active} shuffle={cfg.presynaptic_shuffle_seed is not None}"
    )
    return BioTaskModel(
        rnn,
        readout_pool=cfg.readout_pool,
        pool_ms=int(cfg.pool_ms),
        dt_ms=float(cfg.dt_ms),
    )


def train_whisker_frequency(cfg: WhiskerTrainConfig) -> dict[str, Any]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_bio_task_model(cfg)
    trainer = WhiskerTrainer(cfg, model)
    return trainer.train()


@torch.no_grad()
def evaluate_accuracy(
    model: BioTaskModel,
    gen: StimulusGenerator,
    *,
    n_batches: int,
    batch_size: int,
    base_seed: int,
    device: torch.device,
    dtype: torch.dtype,
    h0_std: float,
) -> float:
    model.eval()
    tot = 0.0
    n = 0
    for k in range(n_batches):
        labels = torch.randint(0, 2, (batch_size,), device=device, dtype=torch.long)
        u = gen.sample_batch(labels, base_seed=base_seed + k * 17, device=device, dtype=dtype)
        b = u.shape[0]
        h0 = torch.randn(b, model.rnn.linear.n_total, device=device, dtype=dtype) * float(h0_std)
        logits = model(u, h0)
        tot += accuracy_from_logits(logits, labels) * b
        n += b
    return tot / max(n, 1)


def psychometric_sweep(
    model: BioTaskModel,
    *,
    f_mid_hz: float,
    delta_hz_list: list[float],
    n_eval_batches: int,
    batch_size: int,
    base_seed: int,
    dt_ms: float,
    steps: int,
    h0_std: float,
) -> list[tuple[float, float]]:
    """Return list of (delta_hz, accuracy)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    out: list[tuple[float, float]] = []
    for d in delta_hz_list:
        lo, hi = max(0.0, f_mid_hz - d / 2.0), f_mid_hz + d / 2.0
        gen = StimulusGenerator(StimulusConfig(hz_class0=lo, hz_class1=hi, dt_ms=dt_ms, steps=steps))
        acc = evaluate_accuracy(
            model,
            gen,
            n_batches=n_eval_batches,
            batch_size=batch_size,
            base_seed=base_seed + int(d * 1000),
            device=device,
            dtype=dtype,
            h0_std=h0_std,
        )
        out.append((float(d), float(acc)))
    return out


from nn_model.challenges import registry as _challenge_registry

_challenge_registry.register("whisker_frequency", train_whisker_frequency)

# re-export for tests
__all__ = [
    "WhiskerTrainConfig",
    "TrainHistory",
    "train_whisker_frequency",
    "build_bio_task_model",
    "evaluate_accuracy",
    "psychometric_sweep",
]

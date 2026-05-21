"""Build PMNISTBioTaskModel for permuted sequential MNIST."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from nn_model.challenges.permuted_mnist.model_pmnist import (
    PMNISTBioTaskModel,
    init_thalamic_weights,
)
from nn_model.challenges.whisker_frequency.model import ReadoutPool
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint
from nn_model.tau_config import resolve_tau_ms, tau_summary_line

WeightMode = Literal["conductance", "masked_residual"]


def build_pmnist_task_model(
    csv_path: Path,
    *,
    tau: float = 0.01,
    n_per_bin: int = 50,
    n_per_bin_mode: str = "uniform",
    lambda_scale: float = 0.05,
    n_min: int = 2,
    max_total_neurons: int = 2000,
    spatial_lambda: float = 250.0,
    global_gain: float = 0.8,
    inh_gain: float = 2.0,
    leak_enabled: bool = False,
    dt_ms: float = 1.0,
    synapse_mult_cap: float = 1000.0,
    init_legacy: bool = False,
    fan_in_normalize: bool = True,
    presynaptic_shuffle_seed: int | None = None,
    secondary_input_scale: float = 0.125,
    input_bin: int = 4,
    secondary_input_bin: int = 8,
    readout_bin: int = 8,
    seed: int = 0,
    tau_config: Path | None = None,
    pixels_per_step: int = 1,
    input_scale: float = 0.1,
    learnable_input_gain: bool = True,
    gamma_in_init: float | None = None,
    readout_pool: ReadoutPool = "last",
    pool_ms: int = 50,
    num_classes: int = 10,
    weight_mode: WeightMode = "conductance",
    thalamic_init_scale: float | None = None,
) -> PMNISTBioTaskModel:
    """Instantiate bio RNN + p-MNIST readout (defaults tuned for sequential learning)."""
    torch.manual_seed(int(seed))
    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=tau_config,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    if leak_enabled:
        print(
            tau_summary_line(
                tau_config=tau_config,
                tau_pc_ms=tau_pc,
                tau_pv_ms=tau_pv,
                tau_sst_ms=tau_sst,
                tau_vip_ms=tau_vip,
            )
        )

    input_dim = int(pixels_per_step)
    g_init = float(gamma_in_init if gamma_in_init is not None else input_scale)
    t_scale = float(thalamic_init_scale if thalamic_init_scale is not None else g_init)

    rnn = build_bio_block_sparse_rnn_from_blueprint(
        csv_path,
        tau=float(tau),
        n_per_bin=int(n_per_bin),
        n_per_bin_mode=str(n_per_bin_mode),
        lambda_scale=float(lambda_scale),
        n_min=int(n_min),
        max_total_neurons=int(max_total_neurons),
        spatial_lambda=float(spatial_lambda),
        input_bin=int(input_bin),
        readout_bin=int(readout_bin),
        input_dim=input_dim,
        activation="tanh",
        global_gain=float(global_gain),
        fan_in_normalize=bool(fan_in_normalize),
        verbose_linear=False,
        seed=int(seed),
        inh_gain=float(inh_gain),
        leak_enabled=bool(leak_enabled),
        dt_ms=float(dt_ms),
        tau_m_pc_ms=tau_pc,
        tau_m_pv_ms=tau_pv,
        tau_m_sst_ms=tau_sst,
        tau_m_vip_ms=tau_vip,
        init_legacy=bool(init_legacy),
        synapse_mult_cap=float(synapse_mult_cap),
        secondary_input_bin=int(secondary_input_bin),
        secondary_input_scale=float(secondary_input_scale),
        presynaptic_shuffle_seed=presynaptic_shuffle_seed,
    )
    init_thalamic_weights(rnn, scale=t_scale, seed=int(seed) + 17)

    lin = rnn.linear
    n_active = int(lin.mask_st.sum().item())
    t_steps = 784 // input_dim

    model = PMNISTBioTaskModel(
        rnn,
        num_classes=int(num_classes),
        input_scale=float(input_scale),
        learnable_input_gain=bool(learnable_input_gain),
        gamma_in_init=g_init,
        readout_pool=readout_pool,
        pool_ms=int(pool_ms),
        dt_ms=float(dt_ms),
    )

    if weight_mode == "masked_residual":
        from nn_model.challenges.permuted_mnist.model_masked_residual import attach_masked_residual

        attach_masked_residual(model.rnn)

    print(
        f"PMNISTBioTaskModel: n_total={lin.n_total} active_blocks={n_active} "
        f"T={t_steps} input_dim={input_dim} gamma_in_init={g_init} readout={readout_pool} "
        f"weight_mode={weight_mode} shuffle={presynaptic_shuffle_seed is not None}"
    )
    return model

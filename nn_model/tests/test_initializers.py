"""Roundtrip and conductance init helpers."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_model.initializers import inverse_softplus, initialize_block_parameters_conductance


@pytest.mark.parametrize("m", [1e-3, 0.01, 0.1, 1.0, 3.0])
def test_inverse_softplus_roundtrip(m: float) -> None:
    m_t = torch.tensor(m, dtype=torch.float64)
    theta = inverse_softplus(m_t, m_min=1e-8)
    back = F.softplus(theta)
    assert torch.isfinite(theta).all()
    assert torch.isfinite(back).all()
    assert torch.allclose(back, m_t, rtol=1e-5, atol=1e-6)


def test_initialize_block_parameters_smoke() -> None:
    pd = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    mu = torch.full((3, 3), 0.6).numpy()
    sig = torch.full((3, 3), 0.05).numpy()
    mask = torch.zeros(3, 3, dtype=torch.bool).numpy()
    mask[0, 1] = True
    torch.manual_seed(0)
    initialize_block_parameters_conductance(pd, mu_weight=mu, sigma_weight=sig, mask=mask)
    w = F.softplus(pd["s_00_t_01"])
    assert w.shape == (2, 2)
    assert torch.isfinite(w).all()
    assert float(w.mean()) > 0.0


def test_multiplicity_sqrt_n_synapses() -> None:
    pd = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    mu = np.full((3, 3), 0.6, dtype=np.float64)
    sig = np.full((3, 3), 0.01, dtype=np.float64)
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 1] = True
    n_lo = np.zeros((3, 3), dtype=np.float64)
    n_lo[0, 1] = 100.0
    n_hi = np.zeros((3, 3), dtype=np.float64)
    n_hi[0, 1] = 400.0
    torch.manual_seed(0)
    pd_lo = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    torch.manual_seed(0)
    pd_hi = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    initialize_block_parameters_conductance(
        pd_lo,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        n_synapses=n_lo,
        use_blueprint_multiplicity=True,
        use_blueprint_pathwise_distance=False,
    )
    torch.manual_seed(0)
    initialize_block_parameters_conductance(
        pd_hi,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        n_synapses=n_hi,
        use_blueprint_multiplicity=True,
        use_blueprint_pathwise_distance=False,
    )
    ratio = float(F.softplus(pd_hi["s_00_t_01"]).mean() / F.softplus(pd_lo["s_00_t_01"]).mean())
    assert abs(ratio - 2.0) < 0.05


def test_pathwise_gaussian_weaker_than_no_distance() -> None:
    pd0 = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    pd1 = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    mu = np.full((3, 3), 0.6, dtype=np.float64)
    sig = np.full((3, 3), 0.01, dtype=np.float64)
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 1] = True
    mu_d = np.full((3, 3), np.nan, dtype=np.float64)
    mu_d[0, 1] = 330.0
    sig_d = np.full((3, 3), np.nan, dtype=np.float64)
    sig_d[0, 1] = 40.0
    n_syn = np.ones((3, 3), dtype=np.float64)
    torch.manual_seed(1)
    initialize_block_parameters_conductance(
        pd0,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        mu_dist=mu_d,
        sigma_dist=sig_d,
        n_synapses=n_syn,
        use_blueprint_multiplicity=False,
        use_blueprint_pathwise_distance=False,
    )
    torch.manual_seed(1)
    initialize_block_parameters_conductance(
        pd1,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        mu_dist=mu_d,
        sigma_dist=sig_d,
        n_synapses=n_syn,
        use_blueprint_multiplicity=False,
        use_blueprint_pathwise_distance=True,
    )
    assert float(F.softplus(pd1["s_00_t_01"]).mean()) < float(F.softplus(pd0["s_00_t_01"]).mean())


def test_synapse_mult_cap_reduces_mass_vs_uncapped() -> None:
    pd0 = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    pd1 = nn.ParameterDict({"s_00_t_01": nn.Parameter(torch.zeros(2, 2))})
    mu = np.full((3, 3), 0.6, dtype=np.float64)
    sig = np.full((3, 3), 0.01, dtype=np.float64)
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 1] = True
    n_syn = np.zeros((3, 3), dtype=np.float64)
    n_syn[0, 1] = 10_000.0
    torch.manual_seed(2)
    initialize_block_parameters_conductance(
        pd0,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        n_synapses=n_syn,
        use_blueprint_multiplicity=True,
        use_blueprint_pathwise_distance=False,
        synapse_mult_cap=None,
    )
    torch.manual_seed(2)
    initialize_block_parameters_conductance(
        pd1,
        mu_weight=mu,
        sigma_weight=sig,
        mask=mask,
        n_synapses=n_syn,
        use_blueprint_multiplicity=True,
        use_blueprint_pathwise_distance=False,
        synapse_mult_cap=100.0,
    )
    assert float(F.softplus(pd1["s_00_t_01"]).mean()) < float(F.softplus(pd0["s_00_t_01"]).mean())

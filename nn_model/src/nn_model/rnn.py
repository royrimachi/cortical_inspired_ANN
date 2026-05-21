"""Minimal block-sparse RNN wrapper (Phase 1, no training loop)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from nn_model.bio_sparse_layer import BioSparseRecurrentLinear
from nn_model.blueprint import biological_n_per_bin, load_blueprint_matrices, permute_presynaptic_bundle
from nn_model.initializers import initialize_block_parameters_conductance
from nn_model.topology import block_mask_from_p_density, cell_class_from_bin_label, dale_sign_from_src_labels

_log = logging.getLogger("nn_model.rnn")


def build_leak_alpha_per_unit(
    n_per_bin: torch.Tensor,
    src_labels: Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype,
    leak_enabled: bool,
    dt_ms: float = 1.0,
    tau_pc_ms: float = 20.0,
    tau_pv_ms: float = 10.0,
    tau_sst_ms: float = 15.0,
    tau_vip_ms: float = 15.0,
    leak_alpha_per_bin: Sequence[float] | None = None,
) -> torch.Tensor:
    """Per-unit leak ``α`` in ``(0, 1]`` for ``h' = (1-α)h + α·act(pre)``.

    If ``leak_enabled`` is False, returns all ones (recovers the legacy update ``h' = act(pre)``).

    If ``leak_alpha_per_bin`` is set (length ``num_bins``), each entry is used as ``α_b`` (clamped to
    ``[0, 1]``), ignoring class-based ``tau_*``. Otherwise ``α_b = min(dt_ms / τ_class, 1)``.
    """
    ns = n_per_bin.to(device=device, dtype=torch.long).view(-1)
    n_tot = int(ns.sum().item())
    if not leak_enabled:
        return torch.ones(n_tot, device=device, dtype=dtype)

    if float(dt_ms) <= 0.0:
        raise ValueError("dt_ms must be > 0 when leak_enabled")

    labels = list(src_labels)
    B = len(labels)
    if int(ns.numel()) != B:
        raise ValueError("n_per_bin length must match len(src_labels)")

    bin_alphas: list[float] = []
    if leak_alpha_per_bin is not None:
        if len(leak_alpha_per_bin) != B:
            raise ValueError(f"leak_alpha_per_bin length {len(leak_alpha_per_bin)} != num_bins {B}")
        for x in leak_alpha_per_bin:
            bin_alphas.append(float(min(max(float(x), 0.0), 1.0)))
    else:
        dtm = float(dt_ms)
        for b in range(B):
            cls = cell_class_from_bin_label(labels[b])
            if cls == "PC":
                taum = float(tau_pc_ms)
            elif cls == "PV":
                taum = float(tau_pv_ms)
            elif cls == "SST":
                taum = float(tau_sst_ms)
            elif cls == "VIP":
                taum = float(tau_vip_ms)
            else:
                taum = float(tau_pv_ms)
            if taum <= 0.0 or not np.isfinite(taum):
                ab = 1.0
            else:
                ab = min(dtm / taum, 1.0)
            bin_alphas.append(ab)

    parts: list[torch.Tensor] = []
    for b in range(B):
        nb = int(ns[b].item())
        ab = bin_alphas[b]
        parts.append(torch.full((nb,), ab, device=device, dtype=dtype))
    out = torch.cat(parts, dim=0)
    if out.numel() != n_tot:
        raise RuntimeError("internal: leak alpha size mismatch")
    return out


class BioBlockSparseRNN(nn.Module):
    """Leaky discrete-time state: ``h' = (1-α)⊙h + α⊙act(pre)`` with optional legacy ``α=1``.

    Here ``pre = γ·(W h + b + B_in u)`` with ``B_in u`` injected into ``input_bin``. When
    ``secondary_input_bin`` is set, ``(u · secondary_input_scale) @ B_in_l5^T`` is added into that
    bin slice (scalar thalamus replicated, e.g. L4 primary + scaled L5 leak). When all ``α=1``, this
    reduces to ``h' = act(pre)`` (Phase 1/2 behavior).
    """

    def __init__(
        self,
        linear: BioSparseRecurrentLinear,
        *,
        input_bin: int = 4,
        readout_bin: int = 8,
        input_dim: int = 1,
        activation: str = "tanh",
        global_gain: float = 0.1,
        leak_alpha: torch.Tensor | None = None,
        secondary_input_bin: int | None = None,
        secondary_input_scale: float = 0.125,
    ) -> None:
        super().__init__()
        self.linear = linear
        self.input_bin = int(input_bin)
        self.readout_bin = int(readout_bin)
        self.input_dim = int(input_dim)
        self.secondary_input_bin: int | None = (
            None if secondary_input_bin is None else int(secondary_input_bin)
        )
        gsec = torch.tensor(float(secondary_input_scale), device=linear.sigma_s.device, dtype=linear.sigma_s.dtype)
        self.register_buffer("secondary_input_scale", gsec)
        i0, i1 = linear.segment_slice(self.input_bin)
        n_in = i1 - i0
        self.B_in = nn.Parameter(torch.zeros(n_in, input_dim, device=linear.sigma_s.device, dtype=linear.sigma_s.dtype))
        if self.secondary_input_bin is not None:
            s0, s1 = linear.segment_slice(self.secondary_input_bin)
            n2 = s1 - s0
            self.B_in_l5 = nn.Parameter(
                torch.zeros(n2, input_dim, device=linear.sigma_s.device, dtype=linear.sigma_s.dtype)
            )
        else:
            self.register_parameter("B_in_l5", None)
        self.bias = nn.Parameter(torch.zeros(linear.n_total, device=linear.sigma_s.device, dtype=linear.sigma_s.dtype))
        g = torch.tensor(float(global_gain), device=linear.sigma_s.device, dtype=linear.sigma_s.dtype)
        self.register_buffer("global_gain", g)
        if leak_alpha is None:
            la = torch.ones(linear.n_total, device=linear.sigma_s.device, dtype=linear.sigma_s.dtype)
        else:
            la = leak_alpha.detach().to(device=linear.sigma_s.device, dtype=linear.sigma_s.dtype).view(-1)
            if la.numel() != linear.n_total:
                raise ValueError(f"leak_alpha must have length n_total={linear.n_total}, got {la.numel()}")
        self.register_buffer("leak_alpha", la)
        if activation == "tanh":
            self._act = torch.tanh
        elif activation == "relu":
            self._act = torch.relu
        else:
            raise ValueError(f"unknown activation: {activation}")

    def pre_activation(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        if u.shape[-1] != self.input_dim:
            raise ValueError(f"u last dim {u.shape[-1]} != input_dim {self.input_dim}")
        pre = self.linear(h) + self.bias
        i0, i1 = self.linear.segment_slice(self.input_bin)
        pre[:, i0:i1] = pre[:, i0:i1] + u @ self.B_in.T
        if self.secondary_input_bin is not None and self.B_in_l5 is not None:
            s0, s1 = self.linear.segment_slice(self.secondary_input_bin)
            u2 = u * self.secondary_input_scale.to(device=u.device, dtype=u.dtype)
            pre[:, s0:s1] = pre[:, s0:s1] + u2 @ self.B_in_l5.T
        return pre * self.global_gain

    def forward(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        pre = self.pre_activation(h, u)
        nl = self._act(pre)
        a = self.leak_alpha.to(device=h.device, dtype=h.dtype).view(1, -1)
        return (1.0 - a) * h + a * nl

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        r0, r1 = self.linear.segment_slice(self.readout_bin)
        return h[:, r0:r1]


def build_bio_block_sparse_rnn_from_blueprint(
    csv_path: Path | None,
    *,
    tau: float,
    n_per_bin: int = 2,
    n_per_bin_mode: str = "uniform",
    lambda_scale: float = 0.01,
    n_min: int = 2,
    max_total_neurons: int = 2000,
    spatial_lambda: float | None = None,
    input_bin: int = 4,
    readout_bin: int = 8,
    input_dim: int = 1,
    activation: str = "tanh",
    global_gain: float = 0.1,
    fan_in_normalize: bool = True,
    verbose_linear: bool = False,
    seed: int | None = 42,
    inh_gain: float = 1.0,
    leak_enabled: bool = False,
    dt_ms: float = 1.0,
    tau_m_pc_ms: float = 20.0,
    tau_m_pv_ms: float = 10.0,
    tau_m_sst_ms: float = 15.0,
    tau_m_vip_ms: float = 15.0,
    leak_alpha_per_bin: Sequence[float] | None = None,
    init_legacy: bool = False,
    synapse_mult_cap: float | None = None,
    secondary_input_bin: int | None = None,
    secondary_input_scale: float = 0.125,
    presynaptic_shuffle_seed: int | None = None,
) -> BioBlockSparseRNN:
    """Load blueprint CSV, build mask, Dale signs, linear layer, conductance init, and RNN.

    ``n_per_bin_mode``:
      - ``uniform``: use scalar ``n_per_bin`` for every bin.
      - ``biological``: set per-bin widths from ``n_src`` via :func:`biological_n_per_bin`.

    **Conductance init:** by default uses blueprint ``n_synapses`` (``sqrt`` scaling), ``mu_dist`` /
    ``sigma_dist`` (Gaussian decay, with ``spatial_lambda`` fallback), and per-pathway ``sigma_weight``.
    Set ``init_legacy=True`` to disable multiplicity and pathwise Gaussian (restore Phase-2-style
    ``exp(-mu_dist/\\lambda)`` decay only when ``spatial_lambda>0``).

    ``synapse_mult_cap``: if set and positive, multiplicity uses ``sqrt(min(n_synapses, cap))`` per pathway.

    Phase 3: ``leak_enabled`` with ``dt_ms`` and class ``tau_m_*`` (or ``leak_alpha_per_bin``) builds
    per-unit ``α``; ``inh_gain`` scales outgoing weights from inhibitory presynaptic bins.

    Note: blueprint mask threshold ``tau`` is unrelated to membrane time constants ``tau_m_*``.
    """
    bundle_in = load_blueprint_matrices(csv_path)
    if presynaptic_shuffle_seed is not None:
        bundle = permute_presynaptic_bundle(bundle_in, int(presynaptic_shuffle_seed))
    else:
        bundle = bundle_in
    B: int = int(bundle["num_bins"])
    mode = str(n_per_bin_mode).strip().lower()
    if mode == "uniform":
        n_pb: int | torch.Tensor = int(n_per_bin)
    elif mode == "biological":
        ns = biological_n_per_bin(
            bundle,
            lambda_scale=float(lambda_scale),
            n_min=int(n_min),
            max_total_neurons=int(max_total_neurons),
        )
        n_pb = torch.from_numpy(np.asarray(ns, dtype=np.int64)).to(device=torch.device("cpu"))
    else:
        raise ValueError(f"n_per_bin_mode must be 'uniform' or 'biological', got {n_per_bin_mode!r}")
    p = bundle["p_density"]
    mask_np = block_mask_from_p_density(p, tau=tau)
    sigma_np = dale_sign_from_src_labels(bundle["src_labels"])
    dev = torch.device("cpu")
    dtype = torch.float32
    mask_t = torch.from_numpy(mask_np).to(device=dev)
    sigma_t = torch.from_numpy(sigma_np).to(device=dev, dtype=dtype)
    lin = BioSparseRecurrentLinear(
        B,
        n_pb,
        mask_t,
        sigma_t,
        device=dev,
        dtype=dtype,
        verbose=verbose_linear,
        src_labels=bundle["src_labels"],
        tgt_labels=bundle["tgt_labels"],
        fan_in_normalize=fan_in_normalize,
        inh_gain=float(inh_gain),
    )
    if seed is not None:
        torch.manual_seed(int(seed))
    spatial_lam = (
        float(spatial_lambda) if spatial_lambda is not None and float(spatial_lambda) > 0.0 else None
    )
    use_bp_mult = not bool(init_legacy)
    use_bp_dist = not bool(init_legacy)
    initialize_block_parameters_conductance(
        lin.blocks,
        mu_weight=bundle["mu_weight"],
        sigma_weight=bundle["sigma_weight"],
        mask=mask_np,
        mu_dist=np.asarray(bundle["mu_dist"], dtype=np.float64),
        sigma_dist=np.asarray(bundle["sigma_dist"], dtype=np.float64),
        n_synapses=np.asarray(bundle["n_synapses"], dtype=np.float64),
        spatial_lambda=spatial_lam,
        use_blueprint_multiplicity=use_bp_mult,
        use_blueprint_pathwise_distance=use_bp_dist,
        synapse_mult_cap=float(synapse_mult_cap) if synapse_mult_cap is not None and synapse_mult_cap > 0 else None,
    )
    ns_tensor = lin._n_per_bin
    leak_t = build_leak_alpha_per_unit(
        ns_tensor,
        bundle["src_labels"],
        device=dev,
        dtype=dtype,
        leak_enabled=bool(leak_enabled),
        dt_ms=float(dt_ms),
        tau_pc_ms=float(tau_m_pc_ms),
        tau_pv_ms=float(tau_m_pv_ms),
        tau_sst_ms=float(tau_m_sst_ms),
        tau_vip_ms=float(tau_m_vip_ms),
        leak_alpha_per_bin=leak_alpha_per_bin,
    )
    rnn = BioBlockSparseRNN(
        lin,
        input_bin=input_bin,
        readout_bin=readout_bin,
        input_dim=input_dim,
        activation=activation,
        global_gain=global_gain,
        leak_alpha=leak_t,
        secondary_input_bin=secondary_input_bin,
        secondary_input_scale=float(secondary_input_scale),
    )
    if seed is not None:
        torch.manual_seed(int(seed) + 1)
        with torch.no_grad():
            nn.init.normal_(rnn.B_in, mean=0.5, std=0.25)
            if rnn.B_in_l5 is not None:
                nn.init.normal_(rnn.B_in_l5, mean=0.5, std=0.25)
            rnn.bias.zero_()
    n_active = int(mask_np.sum())
    _log.info(
        "build_bio_block_sparse_rnn_from_blueprint num_bins=%d n_per_bin_mode=%s n_total=%d tau=%g "
        "active_blocks=%d global_gain=%g fan_in_normalize=%s spatial_lambda=%s inh_gain=%g "
        "leak_enabled=%s dt_ms=%g init_legacy=%s bp_mult=%s bp_pathdist=%s",
        B,
        mode,
        lin.n_total,
        tau,
        n_active,
        float(global_gain),
        fan_in_normalize,
        spatial_lambda,
        float(inh_gain),
        bool(leak_enabled),
        float(dt_ms),
        bool(init_legacy),
        use_bp_mult,
        use_bp_dist,
    )
    if leak_enabled:
        alphas = []
        for b in range(B):
            i0, i1 = lin.segment_slice(b)
            ab = float(rnn.leak_alpha[i0].item()) if i0 < i1 else 1.0
            alphas.append(f"{bundle['src_labels'][b]}={ab:.4g}")
        _log.info("leak_alpha (per bin, first unit): %s", ", ".join(alphas))
    return rnn

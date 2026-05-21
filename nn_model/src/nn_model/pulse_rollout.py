"""Shared pulse rollout and dynamics heuristics for audit scripts."""
from __future__ import annotations

import numpy as np
import torch


def _parse_label(label: str) -> tuple[str, str]:
    parts = str(label).split("_", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "UNK", str(label)


def _bin_index_for_label(labels: list[str], want: str) -> int | None:
    for i, lab in enumerate(labels):
        if lab == want:
            return i
    return None


def _bin_mean_abs_flat(flat: torch.Tensor, i0: int, i1: int) -> float:
    """Mean of ``|h|`` over bin slice; empty slice returns ``0.0`` (not ``nan``)."""
    if i0 >= i1:
        return 0.0
    return float(flat[i0:i1].abs().mean().item())


def rollout_mean_abs(
    rnn: torch.nn.Module,
    *,
    steps: int,
    pulse_step: int,
    pulse_width: int,
    pulse_amplitude: float,
    h0_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Return ``(T, B)`` mean |h| per bin, ``(T,)`` global max |h| per step, and a small health dict.

    The health dict contains ``all_finite`` (bool), ``first_bad_step`` (int or None), and
    ``max_pre_at_first_bad`` (float or None) when non-finite ``h`` first appears.
    """
    lin = rnn.linear
    B = lin.num_bins
    rng = torch.Generator(device=lin.sigma_s.device)
    rng.manual_seed(int(seed) + 1000)
    h = torch.randn(1, lin.n_total, device=lin.sigma_s.device, dtype=lin.sigma_s.dtype, generator=rng)
    h = h * float(h0_std)

    series = np.zeros((steps, B), dtype=np.float64)
    max_abs_h = np.zeros(steps, dtype=np.float64)
    first_bad: int | None = None
    max_pre_at_first_bad: float | None = None

    for t in range(steps):
        u = torch.zeros(1, rnn.input_dim, device=h.device, dtype=h.dtype)
        if pulse_width > 0 and pulse_step <= t < pulse_step + pulse_width:
            u[0, 0] = float(pulse_amplitude)
        h_prev = h
        with torch.no_grad():
            h = rnn(h, u)
        if not torch.isfinite(h).all() and first_bad is None:
            first_bad = int(t)
            with torch.no_grad():
                pre_dbg = rnn.pre_activation(h_prev, u)
                max_pre_at_first_bad = float(pre_dbg.abs().max().item())
        flat = h[0]
        max_abs_h[t] = float(flat.abs().max().item())
        for b in range(B):
            i0, i1 = lin.segment_slice(b)
            series[t, b] = _bin_mean_abs_flat(flat, i0, i1)

    health: dict[str, object] = {
        "all_finite": bool(first_bad is None and torch.isfinite(h).all()),
        "first_bad_step": first_bad,
        "max_pre_at_first_bad": max_pre_at_first_bad,
    }
    return series, max_abs_h, health


def rollout_with_pre_stats(
    rnn: torch.nn.Module,
    *,
    steps: int,
    pulse_step: int,
    pulse_width: int,
    pulse_amplitude: float,
    h0_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Like ``rollout_mean_abs`` but also records pre-activation ``|pre|`` max and mean per step.

    Uses the same ``h = rnn(h, u)`` update as :func:`rollout_mean_abs` (including leak when enabled).
    Returns ``series, max_abs_h, pre_max, pre_mean, health`` with the same health dict as
    :func:`rollout_mean_abs`.
    """
    lin = rnn.linear
    B = lin.num_bins
    rng = torch.Generator(device=lin.sigma_s.device)
    rng.manual_seed(int(seed) + 1000)
    h = torch.randn(1, lin.n_total, device=lin.sigma_s.device, dtype=lin.sigma_s.dtype, generator=rng)
    h = h * float(h0_std)

    series = np.zeros((steps, B), dtype=np.float64)
    max_abs_h = np.zeros(steps, dtype=np.float64)
    pre_max = np.zeros(steps, dtype=np.float64)
    pre_mean = np.zeros(steps, dtype=np.float64)
    first_bad: int | None = None
    max_pre_at_first_bad: float | None = None

    for t in range(steps):
        u = torch.zeros(1, rnn.input_dim, device=h.device, dtype=h.dtype)
        if pulse_width > 0 and pulse_step <= t < pulse_step + pulse_width:
            u[0, 0] = float(pulse_amplitude)
        h_prev = h
        with torch.no_grad():
            pre = rnn.pre_activation(h, u)
            pre_max[t] = float(pre.abs().max().item())
            pre_mean[t] = float(pre.abs().mean().item())
            h = rnn(h, u)
        if not torch.isfinite(h).all() and first_bad is None:
            first_bad = int(t)
            max_pre_at_first_bad = float(pre.abs().max().item())
        flat = h[0]
        max_abs_h[t] = float(flat.abs().max().item())
        for b in range(B):
            i0, i1 = lin.segment_slice(b)
            series[t, b] = _bin_mean_abs_flat(flat, i0, i1)

    health: dict[str, object] = {
        "all_finite": bool(first_bad is None and torch.isfinite(h).all()),
        "first_bad_step": first_bad,
        "max_pre_at_first_bad": max_pre_at_first_bad,
    }
    return series, max_abs_h, pre_max, pre_mean, health


def analyze_stdout(
    series: np.ndarray,
    max_abs_h: np.ndarray,
    src_labels: list[str],
    *,
    pulse_step: int,
    pulse_width: int,
    sat_threshold: float,
    quench_i_thr: float,
    quench_pc_thr: float,
    quench_window: int,
) -> dict[str, object]:
    T, B = series.shape
    peak_sat_steps = int(np.sum(max_abs_h >= sat_threshold))

    i4 = _bin_index_for_label(src_labels, "L4_PC")
    i23 = _bin_index_for_label(src_labels, "L23_PC")
    i5 = _bin_index_for_label(src_labels, "L5_PC")

    def first_peak_lag(src_i: int | None, tgt_i: int | None) -> str:
        if src_i is None or tgt_i is None:
            return "n/a"
        post0 = min(pulse_step + max(pulse_width, 1), T - 1)
        base = float(np.mean(series[: max(1, pulse_step), src_i]))
        smax = float(np.max(series[post0:, src_i])) if post0 < T else base
        thr = base + 0.2 * max(smax - base, 1e-6)
        t_src = None
        for t in range(pulse_step, T):
            if series[t, src_i] >= thr:
                t_src = t
                break
        if t_src is None:
            return "n/a"
        tmax = float(np.max(series[t_src:, tgt_i])) if t_src < T else 0.0
        thr_t = 0.15 * max(tmax, 1e-6)
        t_tgt = None
        for t in range(t_src, T):
            if series[t, tgt_i] >= thr_t:
                t_tgt = t
                break
        if t_tgt is None:
            return f"no_tgt_peak (src@{t_src})"
        return f"{int(t_tgt - t_src)}"

    lag_l5 = first_peak_lag(i4, i5)
    lag_l23 = first_peak_lag(i4, i23)

    w1 = pulse_step + pulse_width
    w2 = min(w1 + quench_window, T)
    quench = "n/a"
    if w1 < T:
        any_pc_hi = False
        for b, lab in enumerate(src_labels):
            layer, cell = _parse_label(lab)
            if cell != "PC":
                continue
            if float(np.nanmax(series[w1:w2, b])) >= quench_pc_thr:
                any_pc_hi = True
                break
        any_i_hi = False
        for b, lab in enumerate(src_labels):
            layer, cell = _parse_label(lab)
            if cell == "PC":
                continue
            if float(np.nanmax(series[w1:w2, b])) >= quench_i_thr:
                any_i_hi = True
                break
        if any_pc_hi and any_i_hi:
            quench = "possible_quench"
        elif any_pc_hi and not any_i_hi:
            quench = "no_inhibitory_response"
        else:
            quench = "quiet_post_pulse"

    gmax = float(np.nanmax(max_abs_h)) if max_abs_h.size else 0.0
    if not np.isfinite(series).all() or not np.isfinite(max_abs_h).all():
        verdict = "non_finite"
    elif gmax < 1e-5:
        verdict = "collapsed"
    elif peak_sat_steps > max(3, T // 10):
        verdict = "saturated"
    else:
        verdict = "quiet_ok"

    return {
        "global_max_abs_h": gmax,
        "steps_max_abs_ge_sat": peak_sat_steps,
        "peak_lag_L5_PC_vs_L4": lag_l5,
        "peak_lag_L23_PC_vs_L4": lag_l23,
        "ei_quench_heuristic": quench,
        "verdict": verdict,
    }

#!/usr/bin/env python3
"""Pre-training RNN dynamics audit: pulse L4_PC, record per-bin mean |h|, plot, print heuristics.

Run from ``PartI/nn_model`` with the package on ``PYTHONPATH``::

    conda activate parti_nn
    cd PartI/nn_model
    PYTHONPATH=src python scripts/check_rnn_dynamics.py

Default blueprint: ``nn_model.config.default_blueprint_path()`` (or ``PARTI_BLUEPRINT_CSV``).

Time steps are **0-based** indices ``t = 0 .. T-1``. The pulse is applied on steps
``t`` in ``[pulse_step, pulse_step + pulse_width)`` (half-open), i.e. default
``--pulse-step 5 --pulse-width 1`` is a single pulse on the **sixth** step if you
count from one.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

# Repo layout: .../PartI/nn_model/scripts/this_file.py
_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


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


def _bin_colors(src_labels: list[str]) -> list[tuple[float, float, float]]:
    """E/I palette: PC → red/orange by layer; PV/SST/VIP → blue/cyan by layer+class."""
    layer_order = {"L23": 0, "L4": 1, "L5": 2, "L6": 3}
    iclass_order = {"PV": 0, "SST": 1, "VIP": 2}

    reds = [(0.45, 0.05, 0.08), (0.75, 0.12, 0.1), (0.95, 0.35, 0.12), (1.0, 0.55, 0.2)]
    blues_base = np.linspace(0.25, 0.92, 12)

    out: list[tuple[float, float, float]] = []
    for label in src_labels:
        layer, cell = _parse_label(label)
        if cell == "PC":
            li = layer_order.get(layer, 1)
            li = min(max(li, 0), len(reds) - 1)
            out.append(reds[li])
        else:
            li = layer_order.get(layer, 1)
            ci = iclass_order.get(cell, 0)
            slot = li * 3 + ci
            slot = min(max(slot, 0), len(blues_base) - 1)
            v = float(blues_base[slot])
            # cyan shift for SST/VIP
            if cell == "SST":
                out.append((0.1, 0.45, v))
            elif cell == "VIP":
                out.append((0.15, v, v))
            else:
                out.append((0.12, 0.25, v))
    return [tuple(float(x) for x in c) for c in out]


def write_series_csv(path: Path, series: np.ndarray, src_labels: list[str]) -> None:
    T, B = series.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "bin_index", "bin_label", "mean_abs_h"])
        for t in range(T):
            for b in range(B):
                lab = src_labels[b] if b < len(src_labels) else f"bin{b}"
                w.writerow([t, b, lab, f"{series[t, b]:.8g}"])


def plot_dynamics(
    path: Path,
    series: np.ndarray,
    max_abs_h: np.ndarray,
    src_labels: list[str],
    *,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    T, B = series.shape
    times = np.arange(T)
    colors = _bin_colors(src_labels)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    for b in range(B):
        ax0.plot(times, series[:, b], color=colors[b], linewidth=1.2, label=src_labels[b])

    # Subset legend to reduce clutter (plan)
    prefer = {"L23_PC", "L4_PC", "L5_PC", "L6_PC", "L4_PV", "L4_SST", "L5_PV"}
    handles, labels_txt = ax0.get_legend_handles_labels()
    sel = [(h, lb) for h, lb in zip(handles, labels_txt, strict=True) if lb in prefer]
    if sel:
        ax0.legend([x[0] for x in sel], [x[1] for x in sel], loc="upper left", fontsize=8, framealpha=0.9)
    else:
        ax0.legend(loc="upper left", fontsize=7, ncol=2, framealpha=0.9)

    ax0.set_ylabel("mean |h| per bin")
    ax0.set_title(title)
    ax0.grid(True, alpha=0.3)

    ax1.plot(times, max_abs_h, color="0.2", linewidth=1.0, label="max |h|")
    ax1.set_xlabel("time step (0-based)")
    ax1.set_ylabel("max |h|")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    _ensure_src_on_path()

    from nn_model.blueprint import load_blueprint_matrices
    from nn_model.config import default_blueprint_path
    from nn_model.pulse_rollout import analyze_stdout, rollout_mean_abs
    from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint
    from nn_model.tau_config import resolve_tau_ms, tau_summary_line

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=None, help="Blueprint CSV (default: default_blueprint_path / env)")
    p.add_argument("--n-per-bin", type=int, default=50, help="Neurons per population bin")
    p.add_argument("--tau", type=float, default=0.01, help="Mask threshold on P_density")
    p.add_argument("--steps", type=int, default=50, help="Rollout length T")
    p.add_argument(
        "--pulse-step",
        type=int,
        default=5,
        help="0-based step index where pulse starts (inclusive)",
    )
    p.add_argument("--pulse-width", type=int, default=1, help="Number of consecutive steps with pulse")
    p.add_argument("--pulse-amplitude", type=float, default=1.0, help="Input scalar on L4_PC channel")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed (model init + state noise offset)")
    p.add_argument("--h0-std", type=float, default=1e-2, help="Gaussian std for initial h noise")
    p.add_argument("--input-bin", type=int, default=4, help="Bin index receiving external input (default L4_PC)")
    p.add_argument("--readout-bin", type=int, default=8, help="Readout bin (unused in audit; factory default)")
    p.add_argument("--activation", choices=("tanh", "relu"), default="tanh", help="RNN activation")
    p.add_argument(
        "--global-gain",
        type=float,
        default=0.1,
        help="Pre-tanh scale gamma (Phase 2 homeostat; use 1.0 with --no-fan-in-norm for legacy)",
    )
    p.add_argument(
        "--no-fan-in-norm",
        action="store_true",
        help="Disable mask-aware fan-in 1/sqrt(sum_s M_st n_s) scaling in the recurrent linear map",
    )
    p.add_argument(
        "--legacy-scale",
        action="store_true",
        help="Phase-1 scaling: global_gain=1.0 and fan-in normalization off",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=_NN_MODEL_ROOT / "plots" / "rnn_dynamics_pulse.png",
        help="Output PNG path",
    )
    p.add_argument(
        "--csv-series",
        type=Path,
        default=None,
        help="Optional path for long-format CSV (time, bin_index, bin_label, mean_abs_h); default <output>.csv",
    )
    p.add_argument("--sat-threshold", type=float, default=0.95, help="Saturation proxy on max |h|")
    p.add_argument("--quench-i-threshold", type=float, default=0.02, help="Inhibitory mean|h| for quench heuristic")
    p.add_argument("--quench-pc-threshold", type=float, default=0.05, help="PC mean|h| for quench heuristic")
    p.add_argument("--quench-window", type=int, default=3, help="Steps after pulse end to scan for quench")
    p.add_argument("--verbose-linear", action="store_true", help="Log linear layer construction")
    p.add_argument(
        "--n-per-bin-mode",
        choices=("uniform", "biological"),
        default="uniform",
        help="uniform: fixed --n-per-bin; biological: per-bin counts from blueprint n_src",
    )
    p.add_argument(
        "--lambda-scale",
        type=float,
        default=0.01,
        help="Scale biological n_src (used when --n-per-bin-mode biological)",
    )
    p.add_argument(
        "--n-min",
        type=int,
        default=2,
        help="Minimum neurons per bin (biological mode)",
    )
    p.add_argument(
        "--max-total-neurons",
        type=int,
        default=2000,
        help="Cap on sum of per-bin widths (biological mode)",
    )
    p.add_argument(
        "--spatial-lambda",
        type=float,
        default=0.0,
        help="Fallback distance scale (µm): exp(-mu_dist/λ) when sigma_dist invalid; with default init, "
        "pathwise exp(-mu_dist²/(2 sigma_dist²)) is used first",
    )
    p.add_argument(
        "--init-legacy",
        action="store_true",
        help="Phase-2-style conductance init: no sqrt(n_synapses), no pathwise Gaussian (only exp(-mu_dist/λ) when λ>0)",
    )
    p.add_argument(
        "--inh-gain",
        type=float,
        default=1.0,
        help="Scale recurrent weights from inhibitory presynaptic bins (Dale σ_s<0); 1.0 disables",
    )
    p.add_argument(
        "--leak",
        action="store_true",
        help="Enable leaky integrator: h'=(1-α)h+α·tanh(pre) with α from dt_ms and tau_m_* per cell class",
    )
    p.add_argument(
        "--dt-ms",
        type=float,
        default=1.0,
        help="Discrete step duration (ms) for α=dt_ms/τ_m when --leak is set",
    )
    p.add_argument(
        "--tau-config",
        type=Path,
        default=None,
        help="JSON from extract_membrane_tau.py (tau_ms.PC/PV/SST/VIP); env PARTI_TAU_M_JSON if unset",
    )
    p.add_argument(
        "--tau-pc-ms",
        type=float,
        default=None,
        help="Override PC membrane τ (ms); default from --tau-config / env / 20",
    )
    p.add_argument(
        "--tau-pv-ms",
        type=float,
        default=None,
        help="Override PV membrane τ (ms); default from --tau-config / env / 10",
    )
    p.add_argument(
        "--tau-sst-ms",
        type=float,
        default=None,
        help="Override SST membrane τ (ms); default from --tau-config / env / 15",
    )
    p.add_argument(
        "--tau-vip-ms",
        type=float,
        default=None,
        help="Override VIP membrane τ (ms); default from --tau-config / env / 15",
    )
    p.add_argument(
        "--leak-alpha-per-bin",
        type=str,
        default="",
        help="Optional comma-separated α per bin (length=num_bins); overrides class τ when --leak",
    )
    p.add_argument(
        "--fail-on-nonfinite",
        action="store_true",
        help="Exit with status 1 if rollout produces non-finite hidden states",
    )
    p.add_argument(
        "--synapse-mult-cap",
        type=float,
        default=None,
        help="Cap n_synapses for sqrt multiplicity (positive only); omit for no cap",
    )
    args = p.parse_args()

    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=args.tau_config,
        tau_pc_ms=args.tau_pc_ms,
        tau_pv_ms=args.tau_pv_ms,
        tau_sst_ms=args.tau_sst_ms,
        tau_vip_ms=args.tau_vip_ms,
    )

    if args.legacy_scale:
        global_gain = 1.0
        fan_in_normalize = False
    else:
        global_gain = float(args.global_gain)
        fan_in_normalize = not bool(args.no_fan_in_norm)

    csv_path = args.csv if args.csv is not None else default_blueprint_path()
    bundle = load_blueprint_matrices(csv_path)
    src_labels: list[str] = list(bundle["src_labels"])

    sl = float(args.spatial_lambda)
    spatial_lambda = sl if sl > 0.0 else None

    lapb = None
    raw_lapb = str(args.leak_alpha_per_bin).strip()
    if raw_lapb:
        lapb = [float(x.strip()) for x in raw_lapb.split(",") if x.strip()]
        if len(lapb) != len(bundle["src_labels"]):
            raise SystemExit(
                f"--leak-alpha-per-bin length {len(lapb)} != num_bins {len(bundle['src_labels'])}"
            )

    rnn = build_bio_block_sparse_rnn_from_blueprint(
        csv_path,
        tau=float(args.tau),
        n_per_bin=int(args.n_per_bin),
        n_per_bin_mode=str(args.n_per_bin_mode),
        lambda_scale=float(args.lambda_scale),
        n_min=int(args.n_min),
        max_total_neurons=int(args.max_total_neurons),
        spatial_lambda=spatial_lambda,
        input_bin=int(args.input_bin),
        readout_bin=int(args.readout_bin),
        input_dim=1,
        activation=str(args.activation),
        global_gain=global_gain,
        fan_in_normalize=fan_in_normalize,
        verbose_linear=bool(args.verbose_linear),
        seed=int(args.seed),
        inh_gain=float(args.inh_gain),
        leak_enabled=bool(args.leak),
        dt_ms=float(args.dt_ms),
        tau_m_pc_ms=tau_pc,
        tau_m_pv_ms=tau_pv,
        tau_m_sst_ms=tau_sst,
        tau_m_vip_ms=tau_vip,
        leak_alpha_per_bin=lapb,
        init_legacy=bool(args.init_legacy),
        synapse_mult_cap=float(args.synapse_mult_cap)
        if args.synapse_mult_cap is not None and float(args.synapse_mult_cap) > 0
        else None,
    )

    series, max_abs_h, health = rollout_mean_abs(
        rnn,
        steps=int(args.steps),
        pulse_step=int(args.pulse_step),
        pulse_width=int(args.pulse_width),
        pulse_amplitude=float(args.pulse_amplitude),
        h0_std=float(args.h0_std),
        seed=int(args.seed),
    )

    out_png = Path(args.output).expanduser().resolve()
    csv_series = args.csv_series
    if csv_series is None:
        csv_series = out_png.with_suffix(".csv")
    else:
        csv_series = Path(csv_series).expanduser().resolve()

    title = f"mean |h| per bin (pulse L4_PC @ t={args.pulse_step}, A={args.pulse_amplitude})"
    plot_dynamics(out_png, series, max_abs_h, src_labels, title=title)
    write_series_csv(csv_series, series, src_labels)

    rep = analyze_stdout(
        series,
        max_abs_h,
        src_labels,
        pulse_step=int(args.pulse_step),
        pulse_width=int(args.pulse_width),
        sat_threshold=float(args.sat_threshold),
        quench_i_thr=float(args.quench_i_threshold),
        quench_pc_thr=float(args.quench_pc_threshold),
        quench_window=int(args.quench_window),
    )

    print(f"blueprint: {csv_path}")
    print(
        f"scaling: global_gain={global_gain} fan_in_normalize={fan_in_normalize} "
        f"inh_gain={float(args.inh_gain)} leak={bool(args.leak)} dt_ms={float(args.dt_ms)} "
        f"init_legacy={bool(args.init_legacy)} synapse_mult_cap={args.synapse_mult_cap!r}"
    )
    print(tau_summary_line(tau_config=args.tau_config, tau_pc_ms=tau_pc, tau_pv_ms=tau_pv, tau_sst_ms=tau_sst, tau_vip_ms=tau_vip))
    print(
        f"n_per_bin_mode={args.n_per_bin_mode} spatial_lambda={spatial_lambda} "
        f"lambda_scale={args.lambda_scale} n_min={args.n_min} max_total={args.max_total_neurons}"
    )
    print(f"num_bins={len(src_labels)} n_total={rnn.linear.n_total} steps={args.steps}")
    exit_nonzero = False
    if not bool(health["all_finite"]):
        print(
            f"WARNING: non-finite rollout: first_bad_step={health['first_bad_step']} "
            f"max_pre_at_first_bad={health['max_pre_at_first_bad']}",
            file=sys.stderr,
        )
        if bool(args.fail_on_nonfinite):
            exit_nonzero = True
    print(f"global_max_abs_h={rep['global_max_abs_h']:.6g}")
    print(f"steps_with_max_abs_h>={args.sat_threshold}: {rep['steps_max_abs_ge_sat']}")
    print(f"peak_lag L5_PC vs L4_PC (heuristic): {rep['peak_lag_L5_PC_vs_L4']}")
    print(f"peak_lag L23_PC vs L4_PC (heuristic): {rep['peak_lag_L23_PC_vs_L4']}")
    print(f"E/I quench heuristic: {rep['ei_quench_heuristic']}")
    print(f"verdict: {rep['verdict']}")
    print(f"wrote PNG: {out_png}")
    print(f"wrote CSV: {csv_series}")
    return 1 if exit_nonzero else 0


if __name__ == "__main__":
    raise SystemExit(main())

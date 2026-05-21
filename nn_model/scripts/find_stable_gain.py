#!/usr/bin/env python3
"""Sweep ``global_gain`` for pulse dynamics; report pre-tanh scale and pick a stable candidate.

Run from ``PartI/nn_model``::

    conda activate parti_nn
    cd PartI/nn_model
    PYTHONPATH=src python scripts/find_stable_gain.py

Selection: among gains with ``quiet_ok`` verdict (non-saturated) and
``pre_max_lo <= max(abs(pre)) <= pre_max_hi`` over the rollout, choose the
**largest** such ``global_gain``. Exit code 1 if none qualify.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def main() -> int:
    _ensure_src_on_path()

    from nn_model.blueprint import load_blueprint_matrices
    from nn_model.config import default_blueprint_path
    from nn_model.pulse_rollout import analyze_stdout, rollout_with_pre_stats
    from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint
    from nn_model.tau_config import resolve_tau_ms, tau_summary_line

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=None, help="Blueprint CSV")
    p.add_argument("--n-per-bin", type=int, default=50)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--pulse-step", type=int, default=5)
    p.add_argument("--pulse-width", type=int, default=1)
    p.add_argument("--pulse-amplitude", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--h0-std", type=float, default=1e-2)
    p.add_argument("--input-bin", type=int, default=4)
    p.add_argument("--readout-bin", type=int, default=8)
    p.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    p.add_argument(
        "--gains",
        type=str,
        default="0.5,0.1,0.05,0.02,0.01,0.005",
        help="Comma-separated global_gain candidates (high to low recommended)",
    )
    p.add_argument("--no-fan-in-norm", action="store_true", help="Disable fan-in normalization during sweep")
    p.add_argument("--pre-max-lo", type=float, default=1.0, help="Lower bound on max |pre| over time")
    p.add_argument("--pre-max-hi", type=float, default=2.5, help="Upper bound on max |pre| over time")
    p.add_argument("--sat-threshold", type=float, default=0.95)
    p.add_argument("--quench-i-threshold", type=float, default=0.02)
    p.add_argument("--quench-pc-threshold", type=float, default=0.05)
    p.add_argument("--quench-window", type=int, default=3)
    p.add_argument(
        "--n-per-bin-mode",
        choices=("uniform", "biological"),
        default="uniform",
        help="uniform: fixed --n-per-bin; biological: widths from blueprint n_src",
    )
    p.add_argument("--lambda-scale", type=float, default=0.01)
    p.add_argument("--n-min", type=int, default=2)
    p.add_argument("--max-total-neurons", type=int, default=2000)
    p.add_argument(
        "--spatial-lambda",
        type=float,
        default=0.0,
        help="If >0, fallback exp(-mu_dist/lambda) when sigma_dist unusable; pathwise Gaussian used by default",
    )
    p.add_argument(
        "--init-legacy",
        action="store_true",
        help="Legacy conductance init (no sqrt n_synapses, no pathwise Gaussian)",
    )
    p.add_argument(
        "--inh-gain",
        type=float,
        default=1.0,
        help="Inhibitory presynaptic pathway gain (default 1)",
    )
    p.add_argument(
        "--leak",
        action="store_true",
        help="Enable leaky state update (same semantics as check_rnn_dynamics.py)",
    )
    p.add_argument("--dt-ms", type=float, default=1.0)
    p.add_argument(
        "--tau-config",
        type=Path,
        default=None,
        help="JSON from extract_membrane_tau.py; env PARTI_TAU_M_JSON if unset",
    )
    p.add_argument(
        "--tau-pc-ms",
        type=float,
        default=None,
        help="Override PC τ (ms); default from --tau-config / env / 20",
    )
    p.add_argument("--tau-pv-ms", type=float, default=None, help="Override PV τ (ms); default from config / 10")
    p.add_argument("--tau-sst-ms", type=float, default=None, help="Override SST τ (ms); default from config / 15")
    p.add_argument("--tau-vip-ms", type=float, default=None, help="Override VIP τ (ms); default from config / 15")
    p.add_argument(
        "--leak-alpha-per-bin",
        type=str,
        default="",
        help="Comma-separated α per bin; overrides τ when --leak",
    )
    p.add_argument(
        "--fail-on-nonfinite",
        action="store_true",
        help="Exit 1 if any rollout had non-finite hidden states (same flag as check_rnn_dynamics.py)",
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

    gain_list = [float(x.strip()) for x in args.gains.split(",") if x.strip()]
    if not gain_list:
        print("No gains parsed", file=sys.stderr)
        return 1

    csv_path = args.csv if args.csv is not None else default_blueprint_path()
    bundle = load_blueprint_matrices(csv_path)
    src_labels: list[str] = list(bundle["src_labels"])

    lapb = None
    raw_lapb = str(args.leak_alpha_per_bin).strip()
    if raw_lapb:
        lapb = [float(x.strip()) for x in raw_lapb.split(",") if x.strip()]
        if len(lapb) != len(src_labels):
            print(
                f"--leak-alpha-per-bin length {len(lapb)} != num_bins {len(src_labels)}",
                file=sys.stderr,
            )
            return 1

    fan_in_normalize = not bool(args.no_fan_in_norm)
    sl = float(args.spatial_lambda)
    spatial_lambda = sl if sl > 0.0 else None
    print(f"blueprint: {csv_path}")
    print(
        f"fan_in_normalize={fan_in_normalize} n_per_bin_mode={args.n_per_bin_mode} "
        f"spatial_lambda={spatial_lambda} steps={args.steps} gains={gain_list} "
        f"inh_gain={float(args.inh_gain)} leak={bool(args.leak)} dt_ms={float(args.dt_ms)} "
        f"init_legacy={bool(args.init_legacy)} synapse_mult_cap={args.synapse_mult_cap!r}"
    )
    print(f"pre-|activation| window: [{args.pre_max_lo}, {args.pre_max_hi}]")
    print(tau_summary_line(tau_config=args.tau_config, tau_pc_ms=tau_pc, tau_pv_ms=tau_pv, tau_sst_ms=tau_sst, tau_vip_ms=tau_vip))

    candidates: list[tuple[float, float, float, str]] = []
    any_nonfinite = False

    for g in gain_list:
        gg, fn = float(g), fan_in_normalize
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
            global_gain=gg,
            fan_in_normalize=fn,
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
        series, max_abs_h, pre_max, pre_mean, health = rollout_with_pre_stats(
            rnn,
            steps=int(args.steps),
            pulse_step=int(args.pulse_step),
            pulse_width=int(args.pulse_width),
            pulse_amplitude=float(args.pulse_amplitude),
            h0_std=float(args.h0_std),
            seed=int(args.seed),
        )
        if not bool(health["all_finite"]):
            any_nonfinite = True
            print(
                f"  gain={gg:g}  WARNING non-finite rollout: first_bad_step={health['first_bad_step']} "
                f"max_pre_at_first_bad={health['max_pre_at_first_bad']}",
                file=sys.stderr,
            )
        pmax = float(pre_max.max())
        pmean = float(pre_mean.mean())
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
        verdict = str(rep["verdict"])
        ok_window = args.pre_max_lo <= pmax <= args.pre_max_hi
        ok_verdict = verdict == "quiet_ok"
        print(
            f"gain={gg:8g}  max|pre|={pmax:.6g}  mean|pre|={pmean:.6g}  "
            f"verdict={verdict}  sweet_spot={ok_window}"
        )
        if ok_verdict and ok_window:
            candidates.append((gg, pmax, pmean, verdict))

    if not candidates:
        print("No gain satisfied quiet_ok and pre-activation window.")
        rc = 1
    else:
        best = max(candidates, key=lambda x: x[0])
        print(f"\nBEST_GAIN={best[0]:g}  (max|pre|={best[1]:.6g}, mean|pre|={best[2]:.6g}, verdict={best[3]})")
        rc = 0
    if bool(args.fail_on_nonfinite) and any_nonfinite:
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

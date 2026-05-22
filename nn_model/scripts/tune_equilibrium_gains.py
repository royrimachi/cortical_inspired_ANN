#!/usr/bin/env python3
"""2D grid search over ``global_gain`` × ``inh_gain`` for drift-stable mean |h| (thesis helper).

Stability score (lower is better): ``S = abs(m(t1) - m(t0))`` where ``m(t)`` is the unweighted mean
across bins of ``mean|h|`` at step ``t`` (same series as ``check_rnn_dynamics.py``).

Defaults match a typical "full fidelity" audit: biological ``n_per_bin``, leak on,
``synapse_mult_cap=1000``, and comma-separated gain grids.

Run from ``PartI/nn_model``::

    conda activate parti_nn
    cd PartI/nn_model
    PYTHONPATH=src python scripts/tune_equilibrium_gains.py --help
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

_NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
_PARTI_ROOT = _NN_MODEL_ROOT.parent
_VISUALIZE_BLUEPRINT = _PARTI_ROOT / "brain_data_extraction" / "scripts" / "visualize_blueprint.py"


def _ensure_src_on_path() -> None:
    src = _NN_MODEL_ROOT / "src"
    sp = str(src.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _parse_float_list(s: str) -> list[float]:
    out = [float(x.strip()) for x in str(s).split(",") if x.strip()]
    if not out:
        raise ValueError("empty list")
    return out


def _maybe_render_blueprint(csv_path: Path, out_dir: Path) -> int:
    if not _VISUALIZE_BLUEPRINT.is_file():
        print(f"WARNING: blueprint visualizer not found at {_VISUALIZE_BLUEPRINT}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(_VISUALIZE_BLUEPRINT),
            "--csv",
            str(csv_path.resolve()),
            "--output-dir",
            str(out_dir.resolve()),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
    return int(proc.returncode)


def _write_heatmap(
    path: Path,
    *,
    global_gains: list[float],
    inh_gains: list[float],
    scores: list[list[float]],
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(scores, dtype=np.float64)
    z_plot = np.where(np.isfinite(z) & (z < 1e300), z, np.nan)
    fig, ax = plt.subplots(figsize=(8, 5))
    finite_pos = z_plot[np.isfinite(z_plot) & (z_plot > 0)]
    from matplotlib.colors import LogNorm

    if finite_pos.size and float(np.nanmax(finite_pos) / max(float(np.nanmin(finite_pos)), 1e-30)) > 50:
        vmin = float(np.nanmin(finite_pos))
        vmax = float(np.nanmax(finite_pos))
        norm = LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, 1e-11))
        im = ax.imshow(z_plot, aspect="auto", origin="lower", cmap="viridis", norm=norm)
    else:
        im = ax.imshow(z_plot, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(inh_gains)))
    ax.set_xticklabels([f"{g:g}" for g in inh_gains])
    ax.set_yticks(range(len(global_gains)))
    ax.set_yticklabels([f"{g:g}" for g in global_gains])
    ax.set_xlabel("inh_gain")
    ax.set_ylabel("global_gain")
    ax.set_title("Stability score |m(t1)-m(t0)| (lower better; NaN = invalid)")
    fig.colorbar(im, ax=ax, label="score")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    _ensure_src_on_path()

    import torch

    from nn_model.blueprint import load_blueprint_matrices
    from nn_model.config import default_blueprint_path
    from nn_model.pulse_rollout import analyze_stdout, rollout_mean_abs
    from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint
    from nn_model.tau_config import resolve_tau_ms, tau_summary_line

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=None, help="Blueprint CSV (default: default_blueprint_path)")
    p.add_argument(
        "--global-gains",
        type=str,
        default="0.01,0.03,0.05,0.07",
        help="Comma-separated global_gain values",
    )
    p.add_argument(
        "--inh-gains",
        type=str,
        default="10,15,20,30",
        help="Comma-separated inh_gain values",
    )
    p.add_argument("--metric-t0", type=int, default=25, help="First time index for drift metric (0-based)")
    p.add_argument("--metric-t1", type=int, default=50, help="Second time index for drift metric (0-based)")
    p.add_argument("--steps", type=int, default=51, help="Rollout length; must be > max(metric-t0, metric-t1)")
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--n-per-bin", type=int, default=50)
    p.add_argument("--n-per-bin-mode", choices=("uniform", "biological"), default="biological")
    p.add_argument("--lambda-scale", type=float, default=0.01)
    p.add_argument("--n-min", type=int, default=2)
    p.add_argument("--max-total-neurons", type=int, default=2000)
    p.add_argument("--spatial-lambda", type=float, default=0.0)
    p.add_argument("--init-legacy", action="store_true")
    p.add_argument("--synapse-mult-cap", type=float, default=1000.0, help="Cap for sqrt multiplicity; <=0 disables cap")
    p.add_argument("--no-leak", dest="leak", action="store_false", help="Disable leaky state update")
    p.set_defaults(leak=True)
    p.add_argument("--dt-ms", type=float, default=1.0)
    p.add_argument(
        "--tau-config",
        type=Path,
        default=None,
        help="JSON from extract_membrane_tau.py; env PARTI_TAU_M_JSON if unset",
    )
    p.add_argument("--tau-pc-ms", type=float, default=None, help="Override PC τ (ms); default from config / 20")
    p.add_argument("--tau-pv-ms", type=float, default=None, help="Override PV τ (ms); default from config / 10")
    p.add_argument("--tau-sst-ms", type=float, default=None, help="Override SST τ (ms); default from config / 15")
    p.add_argument("--tau-vip-ms", type=float, default=None, help="Override VIP τ (ms); default from config / 15")
    p.add_argument("--pulse-step", type=int, default=5)
    p.add_argument("--pulse-width", type=int, default=1)
    p.add_argument("--pulse-amplitude", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--h0-std", type=float, default=1e-2)
    p.add_argument("--input-bin", type=int, default=4)
    p.add_argument("--readout-bin", type=int, default=8)
    p.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    p.add_argument("--no-fan-in-norm", action="store_true")
    p.add_argument("--sat-threshold", type=float, default=0.95)
    p.add_argument("--quench-i-threshold", type=float, default=0.02)
    p.add_argument("--quench-pc-threshold", type=float, default=0.05)
    p.add_argument("--quench-window", type=int, default=3)
    p.add_argument("--out-csv", type=Path, default=None, help="Write grid results CSV (default: plots/gain_grid_results.csv)")
    p.add_argument("--heatmap", type=Path, default=None, help="Optional PNG path for score heatmap")
    p.add_argument(
        "--render-blueprint",
        type=Path,
        default=None,
        help="If set, run brain_data_extraction visualize_blueprint.py into this directory first",
    )
    args = p.parse_args()

    tau_pc, tau_pv, tau_sst, tau_vip = resolve_tau_ms(
        tau_config=args.tau_config,
        tau_pc_ms=args.tau_pc_ms,
        tau_pv_ms=args.tau_pv_ms,
        tau_sst_ms=args.tau_sst_ms,
        tau_vip_ms=args.tau_vip_ms,
    )

    t0, t1 = int(args.metric_t0), int(args.metric_t1)
    if t0 < 0 or t1 < 0:
        print("metric indices must be non-negative", file=sys.stderr)
        return 1
    if t0 == t1:
        print("metric-t0 and metric-t1 must differ", file=sys.stderr)
        return 1
    steps = int(args.steps)
    if steps <= max(t0, t1):
        print(f"--steps must be > max(metric-t0, metric-t1) = {max(t0, t1)}, got {steps}", file=sys.stderr)
        return 1

    try:
        gg_list = _parse_float_list(args.global_gains)
        ig_list = _parse_float_list(args.inh_gains)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1

    csv_path = args.csv if args.csv is not None else default_blueprint_path()
    print(tau_summary_line(tau_config=args.tau_config, tau_pc_ms=tau_pc, tau_pv_ms=tau_pv, tau_sst_ms=tau_sst, tau_vip_ms=tau_vip), file=sys.stderr)
    if args.render_blueprint is not None:
        rc = _maybe_render_blueprint(csv_path, args.render_blueprint)
        if rc != 0:
            print("Blueprint render failed (continuing grid anyway)", file=sys.stderr)

    fan_in_normalize = not bool(args.no_fan_in_norm)
    sl = float(args.spatial_lambda)
    spatial_lambda = sl if sl > 0.0 else None
    smc = float(args.synapse_mult_cap) if float(args.synapse_mult_cap) > 0 else None

    labs = list(load_blueprint_matrices(csv_path)["src_labels"])

    rows: list[dict[str, object]] = []
    score_matrix: list[list[float]] = [[math.inf] * len(ig_list) for _ in range(len(gg_list))]

    for i, gg in enumerate(gg_list):
        for j, ig in enumerate(ig_list):
            torch.manual_seed(int(args.seed))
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
                global_gain=float(gg),
                fan_in_normalize=fan_in_normalize,
                verbose_linear=False,
                seed=int(args.seed),
                inh_gain=float(ig),
                leak_enabled=bool(args.leak),
                dt_ms=float(args.dt_ms),
                tau_m_pc_ms=tau_pc,
                tau_m_pv_ms=tau_pv,
                tau_m_sst_ms=tau_sst,
                tau_m_vip_ms=tau_vip,
                leak_alpha_per_bin=None,
                init_legacy=bool(args.init_legacy),
                synapse_mult_cap=smc,
            )
            series, max_abs_h, health = rollout_mean_abs(
                rnn,
                steps=steps,
                pulse_step=int(args.pulse_step),
                pulse_width=int(args.pulse_width),
                pulse_amplitude=float(args.pulse_amplitude),
                h0_std=float(args.h0_std),
                seed=int(args.seed),
            )
            rep = analyze_stdout(
                series,
                max_abs_h,
                labs,
                pulse_step=int(args.pulse_step),
                pulse_width=int(args.pulse_width),
                sat_threshold=float(args.sat_threshold),
                quench_i_thr=float(args.quench_i_threshold),
                quench_pc_thr=float(args.quench_pc_threshold),
                quench_window=int(args.quench_window),
            )

            finite = bool(health["all_finite"])
            m_t0 = float(series[t0].mean()) if finite else float("nan")
            m_t1 = float(series[t1].mean()) if finite else float("nan")
            if finite and math.isfinite(m_t0) and math.isfinite(m_t1):
                score = abs(m_t1 - m_t0)
            else:
                score = float("inf")
            score_matrix[i][j] = score

            rows.append(
                {
                    "global_gain": gg,
                    "inh_gain": ig,
                    f"m_{t0}": m_t0,
                    f"m_{t1}": m_t1,
                    "stability_score": score,
                    "all_finite": finite,
                    "first_bad_step": health["first_bad_step"],
                    "max_pre_at_first_bad": health["max_pre_at_first_bad"],
                    "verdict": rep["verdict"],
                    "global_max_abs_h": rep["global_max_abs_h"],
                }
            )

    rows_sorted = sorted(rows, key=lambda r: (float("inf") if not r["all_finite"] else float(r["stability_score"])))

    out_csv = args.out_csv
    if out_csv is None:
        out_csv = _NN_MODEL_ROOT / "plots" / "gain_grid_results.csv"
    out_csv = Path(out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows_sorted[0].keys()) if rows_sorted else []
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_sorted:
            w.writerow(r)

    print(f"blueprint: {csv_path}")
    print(f"wrote: {out_csv}")
    print(f"metric: mean over bins of mean|h| at t={t0} vs t={t1}; score=|m(t1)-m(t0)| (lower better)")
    print("")
    for r in rows_sorted[: min(20, len(rows_sorted))]:
        print(
            f"  global_gain={r['global_gain']!s:>8}  inh_gain={r['inh_gain']!s:>6}  "
            f"score={r['stability_score']!s:>12}  finite={r['all_finite']}  verdict={r['verdict']}"
        )
    if len(rows_sorted) > 20:
        print(f"  ... ({len(rows_sorted)} rows total; CSV has full table)")

    winner = next((r for r in rows_sorted if r["all_finite"] and math.isfinite(float(r["stability_score"]))), None)
    print("")
    if winner is None:
        print("WINNING: none (all runs non-finite or invalid score)")
        rc = 1
    else:
        print(
            f"WINNING global_gain={winner['global_gain']}  inh_gain={winner['inh_gain']}  "
            f"stability_score={winner['stability_score']}"
        )
        rc = 0

    if args.heatmap is not None:
        _write_heatmap(
            Path(args.heatmap).expanduser().resolve(),
            global_gains=gg_list,
            inh_gains=ig_list,
            scores=score_matrix,
        )
        print(f"wrote heatmap: {args.heatmap}")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())

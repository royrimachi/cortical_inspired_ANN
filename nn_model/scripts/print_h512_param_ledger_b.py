#!/usr/bin/env python3
"""Print H512 p=28 parameter ledgers (A/B/C) and ART B-match sizing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.benchmark.param_ledger import ledger_artificial, ledger_cortical
from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
from nn_model_artificial.param_match import solve_hidden_size
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig, BioModelConfig

ARTIFACTS = (ROOT.parent / "cortical_v2_prep" / "artifacts" / "H512_within_fixedk_pure").resolve()
MANIFEST = ROOT / "grids" / "old_grids" / "sources" / "final_h512_run_manifest.json"
P = 28


def _bio_ledger(cell_type: str, readout_bins: tuple[str, ...]) -> None:
    cfg = BioModelConfig(
        cell=BioCellConfig(cell_type=cell_type, artifacts_dir=ARTIFACTS),  # type: ignore[arg-type]
        input_dim=P,
        pixels_per_step=P,
        readout_bins=readout_bins,
        thalamic_targets=("L4_PC", "L6_PC"),
    )
    model = PMNISTBioModel.from_artifacts(ARTIFACTS, cfg, device="cpu")
    led = ledger_cortical(model)
    b = led.breakdown

    print(f"\n{'=' * 72}")
    print(f"BIO  cell_type={cell_type}  readout={readout_bins}")
    print(f"{'=' * 72}")
    print(f"  A (trainable)        = {led.trainable:,}")
    print(f"  B (gradient_active)  = {led.gradient_active:,}")
    print(f"  C (total_storage)    = {led.total_storage:,}")
    print("  B breakdown:")
    if cell_type == "gru_bio":
        parts = [
            ("plasticity_gradient_active", b.get("plasticity_gradient_active", 0)),
            ("plasticity_r_pv", b.get("plasticity_r_pv", 0)),
            ("plasticity_z_sst", b.get("plasticity_z_sst", 0)),
            ("plasticity_z_vip", b.get("plasticity_z_vip", 0)),
            ("plasticity_h_pc", b.get("plasticity_h_pc", 0)),
            ("gate_biases (3H)", b.get("gate_biases", 0)),
            ("thalamic_active", b.get("thalamic_active", 0)),
            ("readout", b.get("readout", 0)),
        ]
        print(
            "    B = plastic_r_pv + plastic_z_sst + plastic_z_vip + plastic_h_pc + 3H + thal + readout"
        )
    else:
        parts = [
            ("plasticity_gradient_active", b.get("plasticity_gradient_active", 0)),
            ("gate_biases (H)", b.get("gate_biases", 0)),
            ("thalamic_active", b.get("thalamic_active", 0)),
            ("readout", b.get("readout", 0)),
        ]
        print("    B = plastic_rec_active + H + thalamic_active + readout")
    running = 0
    for name, val in parts:
        running += int(val)
        print(f"    + {name:28s} {int(val):6d}  (cumul {running})")
    print(f"    => sum = {running}  (ledger B = {led.gradient_active})")
    if running != led.gradient_active:
        print("    WARNING: manual sum != ledger B")


def _art_gru_formula(h: int, *, input_dim: int = 28, num_classes: int = 10) -> int:
    """Trainable count for BaselineGRUModel (nn.Linear -> nn.GRU -> nn.Linear)."""
    input_proj = input_dim * h + h
    gru_core = 6 * h * h + 6 * h
    readout = num_classes * h + num_classes
    return input_proj + gru_core + readout


def _art_rnn_formula(h: int, *, input_dim: int = 28, num_classes: int = 10) -> int:
    """Trainable count for BaselineRNNModel (nn.Linear -> nn.RNN -> nn.Linear)."""
    input_proj = input_dim * h + h
    rnn_core = 2 * h * h + 2 * h  # weight_ih + weight_hh + bias_ih + bias_hh
    readout = num_classes * h + num_classes
    return input_proj + rnn_core + readout


def _art_section(target_b: int, manifest_row: dict | None) -> None:
    h, actual, delta = solve_hidden_size(target_b, model_type="rnn", input_dim=P)
    closed = _art_rnn_formula(h)
    probe = BaselineRNNModel(P, h)
    led = ledger_artificial(probe, family="rnn")

    print(f"\n{'=' * 72}")
    print(f"ART  BaselineRNNModel  target B = {target_b}")
    print(f"{'=' * 72}")
    print("  Dense baseline: A = B = trainable_all")
    print("  Formula: 2*H^2 + 41*H + 10  (input_dim=28, num_classes=10)")
    print(f"    input_proj  = 28*{h} + {h} = {29 * h}")
    print(f"    RNN core    = 2*{h}^2 + 2*{h} = {2 * h * h + 2 * h}")
    print(f"    readout     = 10*{h} + 10 = {10 * h + 10}")
    print(f"    closed-form @ H={h}: {closed}")
    print(f"  solve_hidden_size -> H={h}, actual={actual}, |delta|={delta}")
    print(f"  ledger_artificial: A=B={led.gradient_active}")

    if manifest_row:
        exp_h = int(manifest_row.get("hidden_size", 0))
        exp_b = int(manifest_row.get("reference_target_B", 0))
        exp_actual = int(manifest_row.get("solved_trainable", 0))
        ok = exp_h == h and exp_b == target_b and exp_actual == actual
        print(
            f"  manifest: H={exp_h} target_B={exp_b} solved={exp_actual}  {'OK' if ok else 'MISMATCH'}"
        )


def _art_gru_section(target_b: int, manifest_row: dict | None) -> None:
    h, actual, delta = solve_hidden_size(target_b, model_type="gru", input_dim=P)
    closed = _art_gru_formula(h)
    probe = BaselineGRUModel(P, h)
    led = ledger_artificial(probe, family="gru")

    print(f"\n{'=' * 72}")
    print(f"ART  BaselineGRUModel  target B = {target_b}")
    print(f"{'=' * 72}")
    print("  Dense baseline: A = B = trainable_all")
    print("  Formula: 6*H^2 + 45*H + 10  (input_dim=28, num_classes=10)")
    print(f"    input_proj  = 28*{h} + {h} = {29 * h}")
    print(f"    GRU core    = 6*{h}^2 + 6*{h} = {6 * h * h + 6 * h}")
    print(f"    readout     = 10*{h} + 10 = {10 * h + 10}")
    print(f"    closed-form @ H={h}: {closed}")
    print(f"  solve_hidden_size -> H={h}, actual={actual}, |delta|={delta}")
    print(f"  ledger_artificial: A=B={led.gradient_active}")

    if manifest_row:
        exp_h = int(manifest_row.get("hidden_size", 0))
        exp_b = int(manifest_row.get("reference_target_B", 0))
        exp_actual = int(manifest_row.get("solved_trainable", 0))
        ok = exp_h == h and exp_b == target_b and exp_actual == actual
        print(
            f"  manifest: H={exp_h} target_B={exp_b} solved={exp_actual}  {'OK' if ok else 'MISMATCH'}"
        )


def _all_manifest_rows(data: dict) -> list[dict]:
    rows: list[dict] = []
    for key in ("bio_runs", "art_runs", "runs"):
        rows.extend(data.get(key, []))
    return rows


def _cross_check() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    all_rows = _all_manifest_rows(data)
    print(f"\n{'=' * 72}")
    print("MANIFEST cross-check (BIO rnn_bio_full + ART RNN p28)")
    print(f"{'=' * 72}")

    checks = [
        (
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
            "rnn_bio_full",
            ("L6_PC", "L5_PC"),
        ),
        (
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_output_pc_minus_l4",
            "rnn_bio_full",
            ("L23_PC", "L5_PC", "L6_PC"),
        ),
    ]
    for run_id, cell_type, ro_bins in checks:
        cfg = BioModelConfig(
            cell=BioCellConfig(cell_type=cell_type, artifacts_dir=ARTIFACTS),  # type: ignore[arg-type]
            input_dim=P,
            pixels_per_step=P,
            readout_bins=ro_bins,
            thalamic_targets=("L4_PC", "L6_PC"),
        )
        model = PMNISTBioModel.from_artifacts(ARTIFACTS, cfg, device="cpu")
        led_b = ledger_cortical(model).gradient_active
        for row in all_rows:
            if row.get("run_id") == run_id:
                man_b = int(row.get("param_B_gradient_active", -1))
                tag = "OK" if man_b == led_b else f"MISMATCH (manifest {man_b} vs ledger {led_b})"
                print(f"  {run_id}: {tag}")
                break

    art_targets = {
        "art_rnn_H512_p28_B10927": 10927,
        "art_rnn_H512_p28_B12117": 12117,
    }
    for run_id, target in art_targets.items():
        man_row = next((r for r in all_rows if r.get("run_id") == run_id), None)
        h, actual, _ = solve_hidden_size(target, model_type="rnn", input_dim=P)
        man_h = int(man_row["hidden_size"]) if man_row else -1
        man_actual = int(man_row["solved_trainable"]) if man_row else -1
        tag = "OK" if man_h == h and man_actual == actual else "MISMATCH"
        print(f"  {run_id}: H={h} actual={actual}  manifest H={man_h} solved={man_actual}  {tag}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gru", action="store_true", help="Print GRU bio + ART B-match only")
    p.add_argument("--rnn", action="store_true", help="Print RNN bio + ART B-match only")
    args = p.parse_args(argv)
    show_gru = args.gru or (not args.gru and not args.rnn)
    show_rnn = args.rnn or (not args.gru and not args.rnn)

    if not ARTIFACTS.is_dir():
        print(f"error: missing artifacts {ARTIFACTS}", file=sys.stderr)
        return 1

    print(f"Artifacts: {ARTIFACTS}")
    print(f"Manifest:  {MANIFEST}")

    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    all_rows = _all_manifest_rows(data)

    if show_gru:
        _bio_ledger("gru_bio", ("L6_PC", "L5_PC"))
        _bio_ledger("gru_bio", ("L23_PC", "L5_PC", "L6_PC"))
        gru_art = {
            r["run_id"]: r
            for r in all_rows
            if r.get("phase") == "ART"
            and r.get("model_type") == "gru"
            and r.get("pixels_per_step") == 28
        }
        _art_gru_section(11951, gru_art.get("art_gru_H512_p28_B11951"))
        _art_gru_section(13141, gru_art.get("art_gru_H512_p28_B13141"))

    if show_rnn:
        _bio_ledger("rnn_bio_full", ("L6_PC", "L5_PC"))
        _bio_ledger("rnn_bio_full", ("L23_PC", "L5_PC", "L6_PC"))
        rnn_art = {
            r["run_id"]: r
            for r in all_rows
            if r.get("phase") == "ART"
            and r.get("model_type") == "rnn"
            and r.get("pixels_per_step") == 28
        }
        _art_section(10927, rnn_art.get("art_rnn_H512_p28_B10927"))
        _art_section(12117, rnn_art.get("art_rnn_H512_p28_B12117"))

    if show_rnn:
        _cross_check()
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

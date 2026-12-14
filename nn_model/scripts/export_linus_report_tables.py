#!/usr/bin/env python3
"""Export LaTeX table fragments for report_linus_results.tex from run artifacts."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "docs" / "result_report" / "generated_tables.tex"


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_acc(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "---"
    return f"{x:.{digits}f}"


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
    )


def _lr_axis_rows() -> list[str]:
    specs = [
        (
            "gru",
            "gru_bio",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
            "baseline",
            "0.001",
        ),
        (
            "gru",
            "gru_bio",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_lr_down",
            "lr\\_down",
            "0.0005",
        ),
        (
            "gru",
            "gru_bio",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_lr_up",
            "lr\\_up",
            "0.002",
        ),
        (
            "rnnfull",
            "rnn\\_bio\\_full",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
            "baseline",
            "0.005",
        ),
        (
            "rnnfull",
            "rnn\\_bio\\_full",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down",
            "lr\\_down",
            "0.0025",
        ),
        (
            "rnnfull",
            "rnn\\_bio\\_full",
            "H512_p28_fixedk_pure_builtin_lr_axis",
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_up",
            "lr\\_up",
            "0.01",
        ),
    ]
    repair: dict[str, dict] = {}
    repair_csv = RUNS / "grids" / "lr_axis_split" / "pc1_repair" / "grid_summary.csv"
    if repair_csv.is_file():
        with repair_csv.open(encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                repair[row["run_id"]] = row

    lines: list[str] = []
    for family, cell, group, run_id, axis, lr in specs:
        meta = _load_json(RUNS / "biological" / family / group / run_id / "best_meta.json")
        val_acc = meta.get("val_acc") if meta else None
        epoch = meta.get("epoch") if meta else None
        stop = repair.get(run_id, {}).get("stop_reason", "") or "---"
        if repair.get(run_id):
            stop = f"{stop} ({repair[run_id].get('epochs_completed', '?')} ep)"
        lines.append(
            f"    {cell} & {axis} & {lr} & {_fmt_acc(val_acc)} & {epoch if epoch is not None else '---'} "
            f"& {_tex_escape(str(stop))} \\\\"
        )
    return lines


def _temporal_rows() -> list[str]:
    path = RUNS / "bio_vs_art_temporal" / "summary.csv"
    lines: list[str] = []
    with path.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            label = row["label"].replace("bio ", "BIO ").replace("art ", "ART ")
            lines.append(
                f"    {_tex_escape(label)} & "
                f"\\num{{{float(row['prefix_t1']):.4f}}} & "
                f"\\num{{{float(row['prefix_tmid']):.4f}}} & "
                f"\\num{{{float(row['prefix_tfinal']):.4f}}} & "
                f"\\num{{{float(row['prefix_delta']):.4f}}} \\\\"
            )
    return lines


def _stress_rows() -> list[str]:
    path = RUNS / "bio_vs_art_temporal" / "stress" / "prefix_noise.csv"
    want = {
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline": "BIO GRU baseline",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down": "BIO RNN lr down",
        "art_gru_H512_p28_C_full": "ART GRU (C full)",
        "art_rnn_H512_p28_C_full": "ART RNN (C full)",
    }
    by_run: dict[str, dict[float, float]] = {k: {} for k in want}
    with path.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rid = row["run_id"]
            if rid not in want or int(row["timestep"]) != 28:
                continue
            by_run[rid][float(row["level"])] = float(row["prefix_acc"])

    lines: list[str] = []
    for rid, label in want.items():
        accs = by_run[rid]
        lines.append(
            f"    {_tex_escape(label)} & "
            f"\\num{{{accs.get(0.0, 0):.4f}}} & "
            f"\\num{{{accs.get(0.05, 0):.4f}}} & "
            f"\\num{{{accs.get(0.1, 0):.4f}}} & "
            f"\\num{{{accs.get(0.2, 0):.4f}}} \\\\"
        )
    return lines


def _remaining_gru_status() -> list[str]:
    specs = [
        (
            "PC1",
            "lambda\\_half",
            "gru",
            "H512_p28_fixedk_pure_lambda_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_lambda_half",
        ),
        (
            "PC1",
            "pool\\_mean\\_tail",
            "gru",
            "H512_p28_fixedk_pure_pool_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_pool_mean_tail",
        ),
        (
            "PC2",
            "tau\\_extracted",
            "gru",
            "H512_p28_fixedk_pure_tau_axis",
            "gru_bio_H512_p28_fixedk_pure_extracted_tau_extracted",
        ),
        (
            "PC2",
            "output\\_pc\\_minus\\_l4",
            "gru",
            "H512_p28_fixedk_pure_output_axis",
            "gru_bio_H512_p28_fixedk_pure_builtin_output_pc_minus_l4",
        ),
    ]
    lines: list[str] = []
    for machine, axis, family, group, run_id in specs:
        run_dir = RUNS / "biological" / family / group / run_id
        meta = _load_json(run_dir / "best_meta.json")
        if (run_dir / "best_model.pt").is_file() and meta:
            status = "Done"
        elif meta:
            status = "In progress"
        else:
            status = "Planned"
        val = _fmt_acc(meta.get("val_acc") if meta else None)
        ep = meta.get("epoch", "---") if meta else "---"
        lines.append(f"    {machine} & {axis} & {status} & {val} & {ep} \\\\")
    return lines


def main() -> None:
    snapshot = date.today().isoformat()

    def _table_cmd(name: str, colspec: str, header: str, body: list[str]) -> list[str]:
        return [
            f"\\newcommand{{\\{name}}}{{%",
            f"\\begin{{tabular}}{{{colspec}}}",
            "\\toprule",
            header + " \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "}",
            "",
        ]

    parts = [
        "% Auto-generated by scripts/export_linus_report_tables.py — do not edit by hand.",
        f"% Snapshot: {snapshot}",
        "",
        *_table_cmd(
            "LinusTableLrAxis",
            "llcccc",
            "Cell & Axis & LR & Best val acc & Best epoch & Stop / notes",
            _lr_axis_rows(),
        ),
        *_table_cmd(
            "LinusTableTemporal",
            "lcccc",
            "Run & $t{=}1$ & $t{\\approx}14$ & $t{=}28$ & $\\Delta$ acc",
            _temporal_rows(),
        ),
        *_table_cmd(
            "LinusTableStress",
            "lcccc",
            "Run & $\\sigma{=}0$ & $\\sigma{=}0.05$ & $\\sigma{=}0.1$ & $\\sigma{=}0.2$",
            _stress_rows(),
        ),
        *_table_cmd(
            "LinusTableGruRemaining",
            "llccc",
            "Machine & Axis & Status & Best val acc (snapshot) & Best epoch",
            _remaining_gru_status(),
        ),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

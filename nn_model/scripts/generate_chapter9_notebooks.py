#!/usr/bin/env python3
"""Generate Chapter 9 analysis notebooks (13–17)."""

from __future__ import annotations

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": cells,
    }


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


COMMON_SETUP = """from pathlib import Path
import json
import sys

import pandas as pd

ROOT = Path.cwd().resolve()
if not (ROOT / "src" / "nn_model").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "notebooks" / "lib"))

from nn_model.run_layout import resolve_run_dir
from thesis_suite_figures import load_suite_runs, THESIS_MANIFEST

manifest = json.loads(THESIS_MANIFEST.read_text(encoding="utf-8"))
print(f"thesis suite: {manifest['run_count']} runs")


def assert_complete(run_ids: list[str]) -> None:
    missing = [r for r in run_ids if resolve_run_dir(r, root=ROOT) is None]
    if missing:
        raise FileNotFoundError(missing)


def latex_block(run_ids: list[str]) -> None:
    for rid in run_ids:
        d = resolve_run_dir(rid, root=ROOT)
        meta = json.loads((d / "best_meta.json").read_text(encoding="utf-8"))
        print(f"\\\\num{{{meta['val_acc']:.4f}}} ({rid}, epoch {meta['epoch']})")
"""

NOTEBOOKS = {
    "13_chapter9_bio_trainability.ipynb": [
        md(
            "# Chapter 9 — biological trainability and ablations\n\n§9.2–9.3 support notebook. Loads thesis-suite BIO runs only."
        ),
        code(COMMON_SETUP),
        code("""BIO_BASE = [
    "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
    "rnn_bio_H512_p28_fixedk_pure_builtin_baseline",
]
SWEEPS = [
    "gru_bio_H512_p28_fixedk_pure_builtin_lr_up",
    "gru_bio_H512_p28_fixedk_pure_builtin_lr_down",
    "gru_bio_H512_p28_fixedk_pure_builtin_lambda_half",
    "gru_bio_H512_p28_fixedk_pure_builtin_pool_mean_tail",
    "gru_bio_H512_p28_fixedk_pure_extracted_tau_extracted",
    "rnn_bio_full_H512_p28_fixedk_pure_extracted_tau_extracted",
]
assert_complete(BIO_BASE + SWEEPS)
latex_block(BIO_BASE)
"""),
        code("""%matplotlib inline
import matplotlib.pyplot as plt
from thesis_suite_figures import load_metrics_df, short_run_label

fig, ax = plt.subplots(figsize=(9, 5))
for run in load_suite_runs(phase="BIO", group="final"):
    if run.p != 28 or "baseline" not in run.run_id and "lr_" not in run.run_id:
        continue
    if not run.metrics_path.is_file():
        continue
    df = load_metrics_df(run)
    ax.plot(df["epoch"], df["val_acc"], label=short_run_label(run.run_id), alpha=0.85)
ax.set_xlabel("Epoch"); ax.set_ylabel("Val accuracy"); ax.legend(fontsize=7)
ax.set_title("Biological p28 sweeps"); plt.show()
"""),
    ],
    "14_chapter9_clean_fair_pairs.ipynb": [
        md(
            "# Chapter 9 — clean fair pairs (p=28 and p=14)\n\n§9.4: hero curve + prefix-through-time diagnostics."
        ),
        code(COMMON_SETUP),
        code("""PAIRS = [
    "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "art_gru_H512_p28_B11951",
    "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
    "art_gru_H512_p14_B8871",
    "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
    "art_rnn_H512_p28_B10927",
    "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
    "art_rnn_H512_p14_B7847",
]
assert_complete(PAIRS)
latex_block(PAIRS)
"""),
        code("""prefix = pd.read_csv(ROOT / "docs/generated/chapter9/prefix_summary.csv")
display(prefix)
"""),
        code("""# Regenerate figures if needed
import subprocess
subprocess.run([sys.executable, str(ROOT / "scripts/export_chapter9_analysis.py")], check=True, cwd=ROOT)
"""),
    ],
    "15_chapter9_fashion.ipynb": [
        md("# Chapter 9 — Fashion-MNIST transfer\n\n§9.5 fair bio/art pairs on Fashion caches."),
        code(COMMON_SETUP + "\nimport tfg_compare as tc\npaths = tc.init_paths()"),
        code("""FASHION = [
    "gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline",
    "art_gru_H512_p28_fashion_B11951",
    "gru_bio_H512_p14_fashion_fixedk_pure_builtin_baseline",
    "art_gru_H512_p14_fashion_B8871",
    "rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline",
    "art_rnn_H512_p28_fashion_B10927",
    "rnn_bio_full_H512_p14_fashion_fixedk_pure_builtin_baseline",
    "art_rnn_H512_p14_fashion_B7847",
]
assert_complete(FASHION)
latex_block(FASHION)
display(tc.fashion_pairing_tables(paths))
"""),
    ],
    "16_chapter9_random_conn.ipynb": [
        md("# Chapter 9 — brain vs random connectivity\n\n§9.6 ablation at p=28."),
        code(COMMON_SETUP),
        code("""RANDOM = [
    "gru_bio_H512_p28_random_conn_builtin_baseline",
    "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau",
    "rnn_bio_full_H512_p28_random_conn_builtin_baseline",
    "rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau",
    "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
]
assert_complete(RANDOM)
latex_block(RANDOM)
"""),
        code("""rows = []
for rid in RANDOM:
    d = resolve_run_dir(rid, root=ROOT)
    m = json.loads((d / "best_meta.json").read_text())
    rows.append({"run_id": rid, "val_acc": m["val_acc"], "epoch": m["epoch"]})
pd.DataFrame(rows).sort_values("val_acc", ascending=False)
"""),
    ],
    "17_chapter9_trainaug.ipynb": [
        md(
            "# Chapter 9 — train-time input stress\n\n§9.7 noise and dropout with gate diagnostics."
        ),
        code(COMMON_SETUP),
        code("""TRAINAUG = [
    "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "gru_bio_H512_p28_trainaug_noise020",
    "gru_bio_H512_p28_trainaug_drop020",
    "art_gru_H512_p28_B11951",
    "art_gru_H512_p28_trainaug_noise020_B11951",
    "art_gru_H512_p28_trainaug_drop020_B11951",
    "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
    "rnn_bio_full_H512_p28_trainaug_noise020",
]
assert_complete(TRAINAUG)
latex_block(TRAINAUG)
"""),
        code("""gates = pd.read_csv(ROOT / "docs/generated/chapter9/gate_stats_trainaug_summary.csv")
display(gates.groupby("condition")[["r_mean","z_mean","z_sat_low_frac"]].mean())
"""),
        code("""import subprocess
subprocess.run([sys.executable, str(ROOT / "scripts/analyze_trainaug_gates.py")], check=True, cwd=ROOT)
"""),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print(f"wrote {path}")

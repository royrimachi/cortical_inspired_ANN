"""Shared helpers for thesis-suite figure export (runs/biological + runs/artificial)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THESIS_MANIFEST = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"


def resolve_figures_dir() -> Path:
    """Resolve destination directory for exported thesis figures."""
    env_out = os.environ.get("THESIS_FIGURES_OUT", "").strip()
    if env_out:
        return Path(env_out).expanduser().resolve()
    memoria_root = ROOT.parent.parent / "memoria"
    if memoria_root.is_dir():
        return (memoria_root / "figures").resolve()
    return (ROOT / "docs" / "figures" / "thesis_suite").resolve()


MEMORIA_FIGURES = resolve_figures_dir()

Phase = Literal["ART", "BIO"]


@dataclass(frozen=True)
class SuiteRun:
    run_id: str
    phase: Phase
    group: str
    p: int
    model_family: str
    run_dir: Path
    best_val: float | None
    best_epoch: int | None

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.csv"


def _load_manifest_rows() -> list[dict[str, Any]]:
    payload = json.loads(THESIS_MANIFEST.read_text(encoding="utf-8"))
    return list(payload.get("runs", []))


def _best_from_dir(run_dir: Path) -> tuple[float | None, int | None]:
    meta_path = run_dir / "best_meta.json"
    if not meta_path.is_file():
        return None, None
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    acc = raw.get("val_acc", raw.get("best_val_acc"))
    ep = raw.get("epoch", raw.get("best_epoch"))
    return (float(acc) if acc is not None else None, int(ep) if ep is not None else None)


def short_run_label(run_id: str) -> str:
    """Human-readable label without legacy grid names."""
    if run_id.startswith("art_gru"):
        fam = "Std GRU"
    elif run_id.startswith("art_rnn"):
        fam = "Std RNN"
    elif run_id.startswith("gru_bio"):
        fam = "Bio GRU"
    elif run_id.startswith("rnn_bio_full"):
        fam = "Bio RNN"
    elif run_id.startswith("rnn_bio"):
        fam = "Bio RNN PC"
    else:
        fam = run_id.split("_")[0]

    p = 14 if "_p14_" in run_id else 28
    if "fashion" in run_id:
        tag = "Fashion"
    elif "trainaug_noise" in run_id:
        tag = "Noise"
    elif "trainaug_drop" in run_id:
        tag = "Dropout"
    elif "random_conn" in run_id:
        tag = "RandConn" + (" τ*" if run_id.endswith("_const_tau") else "")
    elif "lr_up" in run_id:
        tag = "LR↑"
    elif "lr_down" in run_id:
        tag = "LR↓"
    elif "lambda_half" in run_id:
        tag = "λ½"
    elif "pool_mean_tail" in run_id:
        tag = "MeanTail"
    elif "output_pc_minus_l4" in run_id:
        tag = "NoL4"
    elif "extracted_tau" in run_id:
        tag = "τ ext"
    elif "B13141" in run_id or "B12117" in run_id:
        tag = "Alt readout"
    else:
        tag = "Baseline"
    return f"{fam} p{p} {tag}"


def load_suite_runs(
    *,
    phase: Phase | None = None,
    group: str | None = None,
) -> list[SuiteRun]:
    from nn_model.run_layout import resolve_run_dir

    out: list[SuiteRun] = []
    for row in _load_manifest_rows():
        rid = str(row["run_id"])
        ph = str(row.get("phase", ""))
        if phase is not None and ph != phase:
            continue
        grp = str(row.get("group") or "unknown")
        if group is not None and grp != group:
            continue
        run_dir = resolve_run_dir(rid, root=ROOT)
        if run_dir is None:
            continue
        best_val, best_epoch = _best_from_dir(run_dir)
        out.append(
            SuiteRun(
                run_id=rid,
                phase=ph,  # type: ignore[arg-type]
                group=grp,
                p=int(row.get("p", row.get("pixels_per_step", 28))),
                model_family=str(row.get("model_family", "")),
                run_dir=run_dir,
                best_val=best_val,
                best_epoch=best_epoch,
            )
        )
    return out


def load_metrics_df(run: SuiteRun) -> pd.DataFrame:
    if not run.metrics_path.is_file():
        raise FileNotFoundError(run.metrics_path)
    return pd.read_csv(run.metrics_path)


def canonical_art_final_runs() -> list[SuiteRun]:
    ids = (
        "art_gru_H512_p14_B8871",
        "art_rnn_H512_p14_B7847",
        "art_gru_H512_p28_B11951",
        "art_rnn_H512_p28_B10927",
    )
    by_id = {r.run_id: r for r in load_suite_runs(phase="ART")}
    return [by_id[i] for i in ids if i in by_id]


def canonical_bio_final_runs() -> list[SuiteRun]:
    ids = (
        "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
    )
    by_id = {r.run_id: r for r in load_suite_runs(phase="BIO")}
    return [by_id[i] for i in ids if i in by_id]

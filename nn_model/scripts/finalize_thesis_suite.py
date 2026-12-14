#!/usr/bin/env python3
"""Merge Slurm task shards, audit runs, and compare against reference thesis tables."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.manifest_paths import resolve_manifest_path  # noqa: E402
from nn_model.thesis_audit import AuditResult, audit_suite  # noqa: E402

DEFAULT_MANIFEST = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"
DEFAULT_GRID_DIR = ROOT / "runs" / "grids" / "thesis_suite"
DEFAULT_REF_TABLES = ROOT / "docs" / "generated" / "results_synthesis" / "tables.tex"


@dataclass(frozen=True)
class ReferenceEntry:
    section: str
    label: str
    run_id: str
    ref_val_acc: float


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({k for r in rows for k in r})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _strip_tex_cell(cell: str) -> str:
    s = cell.strip()
    m = re.match(r"\\cellcolor\{[^}]+\}\s*(.*)", s)
    if m:
        s = m.group(1).strip()
    return s


def _parse_float_or_none(cell: str) -> float | None:
    s = _strip_tex_cell(cell)
    try:
        return float(s)
    except ValueError:
        return None


def _extract_macro_rows(tex_text: str, macro_name: str) -> list[list[str]]:
    pattern = re.compile(
        rf"\\newcommand\{{\\{re.escape(macro_name)}\}}\{{.*?\\midrule(.*?)\\bottomrule",
        re.DOTALL,
    )
    m = pattern.search(tex_text)
    if not m:
        return []
    body = m.group(1)
    rows: list[list[str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or not line.endswith("\\\\"):
            continue
        line = line[:-2].strip()
        rows.append([c.strip() for c in line.split("&")])
    return rows


def _read_reference_tables_text(tables_path: Path, *, prefer_git_head: bool = False) -> str:
    """Read reference tables.tex, falling back to git HEAD if already overwritten locally."""
    if prefer_git_head:
        repo_root = ROOT.parent
        try:
            rel = tables_path.resolve().relative_to(repo_root.resolve()).as_posix()
            st = subprocess.run(
                ["git", "status", "--porcelain", "--", rel],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if st.returncode == 0 and st.stdout.strip():
                show = subprocess.run(
                    ["git", "show", f"HEAD:{rel}"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if show.returncode == 0 and show.stdout.strip():
                    return show.stdout
        except (OSError, ValueError):
            pass
    if not tables_path.is_file():
        return ""
    return tables_path.read_text(encoding="utf-8")


def parse_reference_tables(
    tables_path: Path, *, prefer_git_head: bool = False
) -> list[ReferenceEntry]:
    """Extract published reference validation accuracies from synthesis tables.tex."""
    text = _read_reference_tables_text(tables_path, prefer_git_head=prefer_git_head)
    if not text:
        return []
    entries: list[ReferenceEntry] = []

    def add(section: str, label: str, run_id: str, val: float | None) -> None:
        if val is not None:
            entries.append(
                ReferenceEntry(section=section, label=label, run_id=run_id, ref_val_acc=val)
            )

    for cols in _extract_macro_rows(text, "SynthesisFairPktTwentyEight"):
        if len(cols) >= 4:
            fam = "gru" if "GRU" in cols[0] else "rnn"
            if fam == "gru":
                add(
                    "Fair p=28",
                    "Bio GRU",
                    "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add(
                    "Fair p=28", "Std GRU", "art_gru_H512_p28_B11951", _parse_float_or_none(cols[3])
                )
            else:
                add(
                    "Fair p=28",
                    "Bio RNN",
                    "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add(
                    "Fair p=28", "Std RNN", "art_rnn_H512_p28_B10927", _parse_float_or_none(cols[3])
                )

    for cols in _extract_macro_rows(text, "SynthesisFairPktFourteen"):
        if len(cols) >= 4:
            fam = "gru" if "GRU" in cols[0] else "rnn"
            if fam == "gru":
                add(
                    "Fair p=14",
                    "Bio GRU",
                    "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add("Fair p=14", "Std GRU", "art_gru_H512_p14_B8871", _parse_float_or_none(cols[3]))
            else:
                add(
                    "Fair p=14",
                    "Bio RNN",
                    "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add("Fair p=14", "Std RNN", "art_rnn_H512_p14_B7847", _parse_float_or_none(cols[3]))

    for cols in _extract_macro_rows(text, "SynthesisRandomConn"):
        if len(cols) >= 4:
            fam = "gru" if "GRU" in cols[0] else "rnn"
            if fam == "gru":
                add(
                    "Random Conn",
                    "GRU Random",
                    "gru_bio_H512_p28_random_conn_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add(
                    "Random Conn",
                    "GRU Random const tau",
                    "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau",
                    _parse_float_or_none(cols[3]),
                )
            else:
                add(
                    "Random Conn",
                    "RNN Random",
                    "rnn_bio_full_H512_p28_random_conn_builtin_baseline",
                    _parse_float_or_none(cols[2]),
                )
                add(
                    "Random Conn",
                    "RNN Random const tau",
                    "rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau",
                    _parse_float_or_none(cols[3]),
                )

    fashion_map = {
        ("Bio GRU", "$p=28$", "bio"): "gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline",
        ("Bio GRU", "$p=28$", "standard"): "art_gru_H512_p28_fashion_B11951",
        ("Bio RNN", "$p=28$", "bio"): "rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline",
        ("Bio RNN", "$p=28$", "standard"): "art_rnn_H512_p28_fashion_B10927",
        ("Bio GRU", "$p=14$", "bio"): "gru_bio_H512_p14_fashion_fixedk_pure_builtin_baseline",
        ("Bio GRU", "$p=14$", "standard"): "art_gru_H512_p14_fashion_B8871",
        ("Bio RNN", "$p=14$", "bio"): "rnn_bio_full_H512_p14_fashion_fixedk_pure_builtin_baseline",
        ("Bio RNN", "$p=14$", "standard"): "art_rnn_H512_p14_fashion_B7847",
    }
    for cols in _extract_macro_rows(text, "SynthesisFashion"):
        if len(cols) >= 4:
            key = (cols[0], cols[1], cols[2])
            rid = fashion_map.get(key)
            if rid:
                add("Fashion", f"{cols[0]} {cols[1]} {cols[2]}", rid, _parse_float_or_none(cols[3]))

    trainaug_map = {
        ("GRU", "noise"): (
            "gru_bio_H512_p28_trainaug_noise020",
            "art_gru_H512_p28_trainaug_noise020_B11951",
        ),
        ("GRU", "drop"): (
            "gru_bio_H512_p28_trainaug_drop020",
            "art_gru_H512_p28_trainaug_drop020_B11951",
        ),
        ("RNN", "noise"): (
            "rnn_bio_full_H512_p28_trainaug_noise020",
            "art_rnn_H512_p28_trainaug_noise020_B10927",
        ),
        ("RNN", "drop"): (
            "rnn_bio_full_H512_p28_trainaug_drop020",
            "art_rnn_H512_p28_trainaug_drop020_B10927",
        ),
    }
    for cols in _extract_macro_rows(text, "SynthesisTrainaug"):
        if len(cols) >= 4:
            pair = trainaug_map.get((cols[0], cols[1]))
            if pair:
                bio_id, art_id = pair
                add("Trainaug", f"Bio {cols[0]} {cols[1]}", bio_id, _parse_float_or_none(cols[2]))
                add("Trainaug", f"Std {cols[0]} {cols[1]}", art_id, _parse_float_or_none(cols[3]))

    return entries


def _load_shards(grid_dir: Path) -> dict[str, dict]:
    shard_dir = grid_dir / "task_results"
    shards: dict[str, dict] = {}
    if not shard_dir.is_dir():
        return shards
    for p in sorted(shard_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rid = str(data.get("run_id", p.stem))
        shards[rid] = data
    return shards


def _merge_error_logs(grid_dir: Path) -> None:
    err_dir = grid_dir / "task_errors"
    if not err_dir.is_dir():
        return
    files = sorted(err_dir.glob("*.log"))
    if not files:
        return
    parts = [f.read_text(encoding="utf-8", errors="replace").rstrip() for f in files]
    _atomic_write_text(grid_dir / "grid_errors.log", "\n\n".join(parts) + "\n")


def _read_run_config_summary(run_dir_str: str) -> dict:
    if not run_dir_str:
        return {}
    cfg_path = Path(run_dir_str) / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def finalize_suite(
    *,
    manifest_path: Path,
    grid_dir: Path,
    reference_tables: Path,
    allow_partial: bool = False,
) -> int:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_runs = list(payload["runs"])
    manifest_by_id = {str(r["run_id"]): r for r in manifest_runs}

    shards = _load_shards(grid_dir)
    audits = audit_suite(
        frozenset(manifest_by_id.keys()),
        root=ROOT,
        manifest_rows=manifest_by_id,
    )
    audit_by_id: dict[str, AuditResult] = {a.run_id: a for a in audits}

    merged_rows: list[dict] = []
    missing_indices: list[int] = []
    repro_val_by_id: dict[str, float | None] = {}

    for idx, r in enumerate(manifest_runs):
        rid = str(r["run_id"])
        audit = audit_by_id.get(rid)
        shard = shards.get(rid, {})
        out_dir = resolve_manifest_path(str(r["output_dir"]), nn_root=ROOT)
        cfg = _read_run_config_summary(audit.run_dir if audit and audit.run_dir else str(out_dir))

        status = str(shard.get("status", ""))
        if audit is not None and audit.status == "complete":
            status = "ok"
        elif not status:
            status = audit.status if audit is not None else "pending"

        val_acc = (
            audit.val_acc if audit and audit.val_acc is not None else shard.get("best_val_acc")
        )
        val_acc_f = float(val_acc) if val_acc not in ("", None) else None
        repro_val_by_id[rid] = val_acc_f

        best_ep = (
            audit.best_epoch
            if audit and audit.best_epoch is not None
            else shard.get("best_epoch", "")
        )
        row = {
            "manifest_index": idx,
            "run_id": rid,
            "phase": r["phase"],
            "p": r.get("p", r.get("pixels_per_step")),
            "axis_change": r.get("axis_change", ""),
            "status": status,
            "audit_status": audit.status if audit else "unknown",
            "output_dir": audit.run_dir if (audit and audit.run_dir) else str(out_dir),
            "best_val_acc": val_acc_f if val_acc_f is not None else "",
            "best_epoch": best_ep if best_ep is not None else "",
            "final_val_acc": shard.get("final_val_acc", ""),
            "stop_reason": shard.get("stop_reason") or cfg.get("stop_reason", ""),
            "epochs_completed": shard.get("epochs_completed") or cfg.get("epochs_completed", ""),
            "baseline_trainable": shard.get("baseline_trainable")
            or cfg.get("baseline_trainable", ""),
            "param_match_delta": shard.get("param_match_delta") or cfg.get("param_match_delta", ""),
            "error": shard.get("error", ""),
        }
        merged_rows.append(row)

        if audit is None or audit.status != "complete":
            missing_indices.append(idx)

    _atomic_write_csv(grid_dir / "grid_summary.csv", merged_rows)
    _merge_error_logs(grid_dir)

    prefer_head = reference_tables.resolve() == DEFAULT_REF_TABLES.resolve()
    ref_entries = parse_reference_tables(reference_tables, prefer_git_head=prefer_head)
    comp_items: list[dict] = []
    md_lines = [
        "# H512 Thesis Suite Reproduction Comparison",
        "",
        f"- Manifest runs: `{len(manifest_runs)}`",
        f"- Audit complete: `{len(manifest_runs) - len(missing_indices)}/{len(manifest_runs)}`",
        f"- Missing/untrusted: `{len(missing_indices)}`",
        "",
    ]
    if missing_indices:
        idx_spec = ",".join(str(i) for i in missing_indices)
        md_lines.extend([f"Retry incomplete tasks with: `--array={idx_spec}`", ""])

    if ref_entries:
        md_lines.extend(
            [
                "| Section | Condition | Run ID | Reference val | Reproduced val | Delta |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for entry in ref_entries:
            repro = repro_val_by_id.get(entry.run_id)
            delta = (repro - entry.ref_val_acc) if repro is not None else None
            repro_s = f"{repro:.4f}" if repro is not None else "---"
            delta_s = f"{delta:+.4f}" if delta is not None else "---"
            md_lines.append(
                f"| {entry.section} | {entry.label} | `{entry.run_id}` | "
                f"{entry.ref_val_acc:.4f} | {repro_s} | {delta_s} |"
            )
            comp_items.append(
                {
                    "section": entry.section,
                    "label": entry.label,
                    "run_id": entry.run_id,
                    "reference_val_acc": entry.ref_val_acc,
                    "reproduced_val_acc": repro,
                    "delta": delta,
                }
            )
    else:
        md_lines.append(f"_No reference entries parsed from `{reference_tables}`._")

    _atomic_write_text(grid_dir / "reproduction_comparison.md", "\n".join(md_lines) + "\n")
    _atomic_write_text(
        grid_dir / "reproduction_comparison.json",
        json.dumps(
            {
                "total_runs": len(manifest_runs),
                "complete_runs": len(manifest_runs) - len(missing_indices),
                "missing_indices": missing_indices,
                "comparisons": comp_items,
            },
            indent=2,
        )
        + "\n",
    )

    n_complete = len(manifest_runs) - len(missing_indices)
    print(f"Merged {len(merged_rows)} rows -> {grid_dir / 'grid_summary.csv'}")
    print(f"Audit complete: {n_complete}/{len(manifest_runs)}")
    print(f"Comparison report: {grid_dir / 'reproduction_comparison.md'}")
    if missing_indices:
        idx_spec = ",".join(str(i) for i in missing_indices)
        print(f"Missing/untrusted runs ({len(missing_indices)}): --array={idx_spec}")
        return 0 if allow_partial else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--grid-dir", type=Path, default=DEFAULT_GRID_DIR)
    p.add_argument("--reference-tables", type=Path, default=DEFAULT_REF_TABLES)
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even when fewer than all manifest runs are audit-complete.",
    )
    args = p.parse_args(argv)

    return finalize_suite(
        manifest_path=resolve_manifest_path(args.manifest, nn_root=ROOT),
        grid_dir=resolve_manifest_path(args.grid_dir, nn_root=ROOT),
        reference_tables=resolve_manifest_path(args.reference_tables, nn_root=ROOT),
        allow_partial=args.allow_partial,
    )


if __name__ == "__main__":
    raise SystemExit(main())

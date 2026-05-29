#!/usr/bin/env python3
"""Migrate final H512 runs to canonical layout; sweep legacy tree to old_runs/."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    FINAL_RUN_IDS,
    canonical_run_dir,
    is_complete,
    old_runs_root,
    resolve_run_dir,
    runs_root,
)

KEEP_TOP = frozenset({"grids", "README.md", "FINAL_H512_RUNBOOK.md", "old_runs"})
# After migrate_runs, canonical data lives here — do not sweep.
KEEP_DIRS = frozenset({"biological", "artificial"})


def _find_current(run_id: str) -> Path | None:
    rr = runs_root(ROOT)
    for cfg in rr.rglob("config.json"):
        if "old_runs" in cfg.parts:
            continue
        try:
            raw = json.loads(cfg.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rid = str(raw.get("run_id", cfg.parent.name))
        if rid == run_id or cfg.parent.name == run_id:
            return cfg.parent.resolve()
    return None


def migrate_runs(*, apply: bool) -> int:
    moves: list[tuple[Path, Path]] = []
    errors: list[str] = []

    for rid in sorted(FINAL_RUN_IDS):
        dest = canonical_run_dir(rid, root=ROOT)
        src = resolve_run_dir(rid, root=ROOT)
        if src is None:
            src = _find_current(rid)
        if src is None:
            errors.append(f"missing source for {rid}")
            continue
        src = src.resolve()
        dest = dest.resolve()
        if src == dest:
            print(f"ok (already canonical): {rid}")
            continue
        if dest.exists() and any(dest.iterdir()):
            errors.append(f"destination not empty: {dest}")
            continue
        moves.append((src, dest))
        print(f"{'mv' if apply else 'plan'}: {src}\n       -> {dest}")

    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        return 1

    if not apply:
        print(f"\n{len(moves)} run(s) to migrate (dry-run). Use --apply to execute.")
        return 0

    for src, dest in moves:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))
        print(f"moved: {dest.name}")

    return 0


def sweep_to_old_runs(*, apply: bool) -> None:
    rr = runs_root(ROOT)
    old = old_runs_root(ROOT)
    if apply:
        old.mkdir(parents=True, exist_ok=True)

    for child in sorted(rr.iterdir()):
        if not child.is_dir() and child.name not in KEEP_TOP:
            if child.is_file() and child.name in KEEP_TOP:
                continue
            continue
        if child.name in KEEP_TOP or child.name in KEEP_DIRS:
            continue
        target = old / child.name
        print(f"{'sweep' if apply else 'plan sweep'}: {child} -> {target}")
        if apply:
            if target.exists():
                for sub in child.iterdir():
                    dest_sub = target / sub.name
                    if dest_sub.exists():
                        shutil.rmtree(dest_sub)
                    shutil.move(str(sub), str(dest_sub))
                child.rmdir()
            else:
                shutil.move(str(child), str(target))

    # loose files at runs/ root (notebooks, json, etc.)
    for child in sorted(rr.iterdir()):
        if child.is_file() and child.name not in KEEP_TOP:
            target = old / child.name
            print(f"{'sweep file' if apply else 'plan file'}: {child} -> {target}")
            if apply:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    target.unlink()
                shutil.move(str(child), str(target))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="Execute moves (default: dry-run)")
    ap.add_argument("--runs-only", action="store_true", help="Only migrate 22 runs, no sweep")
    args = ap.parse_args()

    rc = migrate_runs(apply=args.apply)
    if rc != 0:
        return rc
    if not args.runs_only:
        sweep_to_old_runs(apply=args.apply)

    if args.apply:
        complete = sum(
            1 for rid in FINAL_RUN_IDS if is_complete(canonical_run_dir(rid, root=ROOT))
        )
        print(f"complete runs: {complete}/{len(FINAL_RUN_IDS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

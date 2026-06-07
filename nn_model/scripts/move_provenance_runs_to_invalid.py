#!/usr/bin/env python3
"""Move provenance-failed runs from biological/artificial to runs/invalid/."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVALID_ROOT = ROOT / "runs" / "invalid"
MANIFEST = INVALID_ROOT / "move_manifest.json"


def _run_ids() -> list[str]:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "list_provenance_retrain_ids.py"), "--comma"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [s.strip() for s in out.stdout.strip().split(",") if s.strip()]


def _find_run_dir(run_id: str) -> Path | None:
    for base in (ROOT / "runs" / "biological", ROOT / "runs" / "artificial"):
        if not base.is_dir():
            continue
        for cfg in base.rglob("config.json"):
            if cfg.parent.name == run_id:
                return cfg.parent.resolve()
    return None


def main() -> int:
    ids = _run_ids()
    if not ids:
        print("No provenance failures under biological/artificial.")
        return 0

    moved: list[dict[str, str]] = []
    skipped: list[str] = []
    for run_id in ids:
        src = _find_run_dir(run_id)
        if src is None:
            skipped.append(run_id)
            continue
        rel = src.relative_to(ROOT / "runs")
        dst = INVALID_ROOT / rel
        if dst.exists():
            print(f"skip (already at invalid): {run_id}", file=sys.stderr)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        moved.append({"run_id": run_id, "to": f"runs/invalid/{rel.as_posix()}"})
        print(f"moved {run_id} -> runs/invalid/{rel.as_posix()}")

    payload = {"moved_count": len(moved), "moved": moved, "skipped_not_found": skipped}
    INVALID_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST} ({len(moved)} moved, {len(skipped)} not found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

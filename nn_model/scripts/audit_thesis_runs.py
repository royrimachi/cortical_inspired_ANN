#!/usr/bin/env python3
"""Audit all thesis-suite runs; exit 1 on pending/untrusted."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import THESIS_SUITE_GROUPS, load_manifest_run_ids  # noqa: E402
from nn_model.thesis_audit import audit_suite  # noqa: E402

MANIFEST = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"


def _load_manifest_rows() -> dict[str, dict]:
    if not MANIFEST.is_file():
        return {}
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {str(r["run_id"]): r for r in payload.get("runs", [])}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit thesis H512 suite runs.")
    p.add_argument("--json", type=Path, default=None, help="Write JSON report to path.")
    p.add_argument("--group", type=str, default=None, help="Comma-separated groups to audit.")
    p.add_argument("--only", type=str, default=None, help="Comma-separated run_ids.")
    args = p.parse_args(argv)

    run_ids = load_manifest_run_ids(root=ROOT)
    if args.only:
        run_ids = frozenset(s.strip() for s in args.only.split(",") if s.strip())
    elif args.group:
        groups = {g.strip() for g in args.group.split(",") if g.strip()}
        run_ids = frozenset()
        for g in groups:
            run_ids |= THESIS_SUITE_GROUPS.get(g, frozenset())

    rows = _load_manifest_rows()
    results = audit_suite(run_ids, root=ROOT, manifest_rows=rows)

    n_complete = sum(1 for r in results if r.status == "complete")
    n_pending = sum(1 for r in results if r.status == "pending")
    n_untrusted = sum(1 for r in results if r.status == "untrusted")

    print(
        f"\nThesis suite audit: {n_complete}/{len(results)} complete, "
        f"{n_pending} pending, {n_untrusted} untrusted\n"
    )
    print(f"{'status':10}  {'val_acc':>8}  {'group':12}  run_id")
    print("-" * 90)
    for r in results:
        val = f"{r.val_acc:.4f}" if r.val_acc is not None else "   ---"
        print(f"{r.status:10}  {val:>8}  {r.group:12}  {r.run_id}")
        for issue in r.issues:
            print(f"             -> {issue}")

    report = [
        {
            "run_id": r.run_id,
            "status": r.status,
            "group": r.group,
            "val_acc": r.val_acc,
            "best_epoch": r.best_epoch,
            "run_dir": r.run_dir,
            "issues": r.issues,
        }
        for r in results
    ]
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}")

    return 0 if n_pending == 0 and n_untrusted == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

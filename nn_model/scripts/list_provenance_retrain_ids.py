#!/usr/bin/env python3
"""List run_ids under runs/biological + runs/artificial that fail strict provenance audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import canonical_run_dir, pixels_from_run_id  # noqa: E402
from nn_model.thesis_audit import _trust_checks, audit_run  # noqa: E402

_LEGACY = "/artifacts/H512/pmnist"
_STALE = "/home/andreu-cuina/"


def _extra_issues(run_id: str, cfg: dict, run_dir: Path) -> list[str]:
    issues: list[str] = []
    cp = str(cfg.get("cache_path", ""))
    if _LEGACY in cp.replace("\\", "/"):
        issues.append("legacy H512 pmnist cache in config")
    for key in ("cache_path", "artifacts_dir", "tau_config", "output_dir"):
        val = cfg.get(key) or (cfg.get("cell") or {}).get("artifacts_dir")
        if val and _STALE in str(val):
            issues.append(f"stale host prefix in {key}")
    try:
        canon = canonical_run_dir(run_id, root=ROOT)
        if run_dir.resolve() != canon.resolve():
            issues.append("non-canonical run directory")
    except ValueError:
        issues.append("unknown run_id layout")
    return issues


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="List runs needing provenance retrain.")
    p.add_argument("--comma", action="store_true", help="Print comma-separated run_ids only.")
    p.add_argument("--json", type=Path, default=None, help="Write JSON report.")
    args = p.parse_args(argv)

    manifest_path = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"
    manifest_rows: dict[str, dict] = {}
    if manifest_path.is_file():
        for row in json.loads(manifest_path.read_text(encoding="utf-8")).get("runs", []):
            manifest_rows[str(row["run_id"])] = row

    candidates: list[tuple[str, list[str]]] = []
    for base in (ROOT / "runs" / "biological", ROOT / "runs" / "artificial"):
        if not base.is_dir():
            continue
        for cfg_path in sorted(base.rglob("config.json")):
            run_dir = cfg_path.parent
            run_id = run_dir.name
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            issues = list(_trust_checks(run_id, run_dir, cfg, nn_root=ROOT))
            issues.extend(_extra_issues(run_id, cfg, run_dir))
            ar = audit_run(run_id, root=ROOT, manifest_row=manifest_rows.get(run_id))
            if ar.status == "pending":
                for msg in ar.issues:
                    if msg not in issues and not msg.startswith("missing"):
                        issues.append(msg)
            if issues:
                candidates.append((run_id, issues))

    if args.json:
        payload = [{"run_id": rid, "issues": iss} for rid, iss in candidates]
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    ids = [rid for rid, _ in sorted(candidates)]
    if args.comma:
        print(",".join(ids))
        return 0

    print(f"Provenance retrain candidates: {len(ids)} / 45 expected\n")
    for rid, issues in sorted(candidates):
        print(rid)
        for i in issues:
            print(f"  - {i}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

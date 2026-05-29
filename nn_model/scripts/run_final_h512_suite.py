#!/usr/bin/env python3
"""Interactive launcher for final H512 suite: preflight, manifest, train missing runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    artifacts_dir,
    cache_path,
    is_complete,
    resolve_run_dir,
)

MANIFEST = ROOT / "grids" / "final_h512" / "master_manifest.json"
BUILD_MANIFEST = ROOT / "grids" / "final_h512" / "build_master_manifest.py"
TRAIN_SCRIPT = ROOT / "scripts" / "train_grid_manifest.py"
GRID_DIR = ROOT / "runs" / "grids" / "final_h512" / "suite_grid"
PREP_ROOT = ROOT.parent / "cortical_v2_prep"
PREP_CONFIG = PREP_ROOT / "configs" / "h512_within_fixedk_pure.yaml"

ARTIFACT_FILES = (
    "topology.pt",
    "within_masks.pt",
)


def _prompt_yn(msg: str, *, default_no: bool = True) -> bool:
    suffix = " [y/N]: " if default_no else " [Y/n]: "
    ans = input(msg + suffix).strip().lower()
    if not ans:
        return not default_no
    return ans in ("y", "yes")


def _find_python() -> str:
    if os.environ.get("PY"):
        return os.environ["PY"]
    for cand in (
        Path.home() / "miniconda3/envs/parti_nn/bin/python",
        Path("/home/tfg/miniconda3/envs/parti_nn/bin/python"),
        Path(sys.executable),
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def check_artifacts() -> list[str]:
    art = artifacts_dir(ROOT)
    missing: list[str] = []
    if not art.is_dir():
        missing.append(f"artifacts dir: {art}")
        return missing
    for name in ARTIFACT_FILES:
        if not (art / name).is_file():
            missing.append(str(art / name))
    bp = art / "blueprint"
    if bp.is_dir():
        if not any(bp.iterdir()):
            missing.append(f"{bp}/ (empty)")
    elif not bp.is_file():
        missing.append(f"{bp}")
    return missing


def check_caches(ps: list[int]) -> list[int]:
    missing: list[int] = []
    for p in ps:
        if not cache_path(p, ROOT).is_file():
            missing.append(p)
    return missing


def run_extract(py: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    subprocess.run(
        [py, "-m", "cortical_v2_prep", "--config", str(PREP_CONFIG), "extract"],
        cwd=str(PREP_ROOT),
        env=env,
        check=True,
    )


def run_build_cache(py: str, p: int) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    subprocess.run(
        [
            py,
            "-m",
            "cortical_v2_prep",
            "--config",
            str(PREP_CONFIG),
            "build_mnist_cache",
            "--pixels-per-step",
            str(p),
        ],
        cwd=str(PREP_ROOT),
        env=env,
        check=True,
    )


def regen_manifest(py: str) -> None:
    subprocess.run([py, str(BUILD_MANIFEST)], cwd=str(ROOT), check=True)


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["runs"]


def scan_runs(rows: list[dict]) -> list[dict]:
    table: list[dict] = []
    for i, r in enumerate(rows, start=1):
        rid = str(r["run_id"])
        out = resolve_run_dir(rid, root=ROOT)
        complete = out is not None and is_complete(out)
        table.append(
            {
                "num": i,
                "run_id": rid,
                "phase": r.get("phase", ""),
                "p": r.get("p", r.get("pixels_per_step")),
                "axis": r.get("axis_change") or "",
                "status": "complete" if complete else "missing",
                "path": str(out) if out else "",
            }
        )
    return table


def print_table(table: list[dict]) -> None:
    n_complete = sum(1 for t in table if t["status"] == "complete")
    print(f"\nFinal H512 suite: {n_complete}/{len(table)} complete\n")
    print(f"{'#':>3}  {'status':8}  {'phase':3}  p   axis                  run_id")
    print("-" * 90)
    for t in table:
        axis = (t["axis"] or "-")[:22].ljust(22)
        print(
            f"{t['num']:3d}  {t['status']:8}  {t['phase']:3}  {t['p']:<2}  {axis}  {t['run_id']}"
        )


def launch_train(py: str, run_ids: list[str]) -> None:
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    only = ",".join(run_ids)
    log = GRID_DIR / "launch.log"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    cmd = [
        py,
        str(TRAIN_SCRIPT),
        "--manifest",
        str(MANIFEST),
        "--grid-dir",
        str(GRID_DIR),
        "--only",
        only,
        "--skip-complete",
    ]
    print(f"\nLaunching: {' '.join(cmd)}")
    print(f"  log: {log}")
    with log.open("a", encoding="utf-8") as fp:
        fp.write("\n" + ("=" * 72) + f"\nonly={only}\n")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=open(log, "a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_file = GRID_DIR / "launch.pid"
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    print(f"Started PID={proc.pid} (detached)")
    print(f"Monitor: tail -f {log}")


def interactive_menu(table: list[dict], py: str) -> None:
    missing = [t for t in table if t["status"] == "missing"]
    while True:
        print_table(table)
        print("\n[A] Train ALL missing  |  [1,3,5] Train selected  |  [q] Quit")
        choice = input("Choice: ").strip()
        if choice.lower() in ("q", "quit", "exit"):
            return
        if choice.lower() in ("a", "all"):
            if not missing:
                print("Nothing missing.")
                continue
            if _prompt_yn(f"Train {len(missing)} missing run(s)?"):
                launch_train(py, [t["run_id"] for t in missing])
            return
        if choice.replace(" ", "").replace(",", " ").split():
            nums: list[int] = []
            for part in choice.replace(",", " ").split():
                try:
                    nums.append(int(part))
                except ValueError:
                    print(f"Invalid number: {part}")
                    nums = []
                    break
            if not nums:
                continue
            by_num = {t["num"]: t for t in table}
            selected = [by_num[n] for n in nums if n in by_num]
            if len(selected) != len(nums):
                print("Some numbers out of range.")
                continue
            to_train = [t for t in selected if t["status"] == "missing"]
            if not to_train:
                print("Selected runs are already complete.")
                continue
            ids = [t["run_id"] for t in to_train]
            if _prompt_yn(f"Train {len(ids)} run(s): {', '.join(ids)}?"):
                launch_train(py, ids)
            return
        print("Unrecognized choice.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Final H512 interactive suite launcher.")
    p.add_argument("--scan-only", action="store_true", help="Print status table and exit.")
    p.add_argument("--regen-manifest", action="store_true", help="Rebuild master_manifest.json.")
    p.add_argument("--no-preflight", action="store_true", help="Skip artifact/cache checks.")
    args = p.parse_args(argv)

    py = _find_python()

    if args.regen_manifest:
        regen_manifest(py)

    if not MANIFEST.is_file():
        print(f"Missing {MANIFEST}; building...")
        regen_manifest(py)

    if not args.no_preflight:
        art_missing = check_artifacts()
        cache_missing = check_caches([14, 28])
        if art_missing or cache_missing:
            print("Preflight — missing:")
            for m in art_missing:
                print(f"  artifact: {m}")
            for c in cache_missing:
                print(f"  cache: pmnist_cache_p{c}.pt")
            if _prompt_yn("Create missing artifacts/caches now?"):
                if art_missing:
                    print("Running cortical_v2_prep extract...")
                    run_extract(py)
                for c in cache_missing:
                    print(f"Building p={c} MNIST cache...")
                    run_build_cache(py, c)
            elif not args.scan_only:
                print("Aborting (preflight failed). Use --no-preflight to skip.")
                return 3

    rows = load_manifest()
    table = scan_runs(rows)

    if args.scan_only:
        print_table(table)
        return 0

    interactive_menu(table, py)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

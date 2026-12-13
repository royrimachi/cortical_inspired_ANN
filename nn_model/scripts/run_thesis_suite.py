#!/usr/bin/env python3
"""Thesis H512 reproduction client: audit, preflight artifacts, train (sequential)."""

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
    THESIS_SUITE_GROUPS,
    artifacts_dir,
    artifacts_dir_random_matched,
    cache_path,
    fashion_cache_path,
    is_fashion_run_id,
    is_random_conn_run_id,
)
from nn_model.thesis_audit import audit_run  # noqa: E402

MANIFEST = ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"
BUILD_MANIFEST = ROOT / "grids" / "thesis_suite" / "build_thesis_manifest.py"
TRAIN_SCRIPT = ROOT / "scripts" / "train_grid_manifest.py"
AUDIT_SCRIPT = ROOT / "scripts" / "audit_thesis_runs.py"
GRID_DIR = ROOT / "runs" / "grids" / "thesis_suite"
PREP_ROOT = ROOT.parent / "cortical_v2_prep"
PREP_CONFIG_PURE = PREP_ROOT / "configs" / "h512_within_fixedk_pure.yaml"
PREP_CONFIG_FASHION_P14 = PREP_ROOT / "configs" / "h512_fashion_p14.yaml"

PURE_ARTIFACT_FILES = ("topology.pt", "within_masks.pt")
RANDOM_ARTIFACT_FILES = ("topology.pt", "within_masks.pt", "w_bio_blocks.pt")


def _prompt_yn(msg: str, *, default_no: bool = True) -> bool:
    suffix = " [y/N]: " if default_no else " [Y/n]: "
    ans = input(msg + suffix).strip().lower()
    if not ans:
        return not default_no
    return ans in ("y", "yes")


def _find_python() -> str:
    """Interpreter for subprocesses: explicit PY, else the active uv/venv Python."""
    if os.environ.get("PY"):
        return os.environ["PY"]
    return sys.executable


def _load_manifest() -> tuple[list[dict], dict[str, dict]]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    runs = payload["runs"]
    by_id = {str(r["run_id"]): r for r in runs}
    return runs, by_id


def _select_run_ids(
    *,
    only: str | None,
    group: str | None,
    train_all: bool,
    all_rows: list[dict],
) -> list[str]:
    if only:
        return [s.strip() for s in only.split(",") if s.strip()]
    if group:
        ids: set[str] = set()
        for g in group.split(","):
            g = g.strip()
            if g:
                ids |= set(THESIS_SUITE_GROUPS.get(g, frozenset()))
        return sorted(ids)
    if train_all:
        return [str(r["run_id"]) for r in all_rows]
    return [str(r["run_id"]) for r in all_rows]


def _artifact_missing(art: Path, *, random_matched: bool = False) -> list[str]:
    missing: list[str] = []
    if not art.is_dir():
        return [f"artifacts dir: {art}"]
    names = RANDOM_ARTIFACT_FILES if random_matched else PURE_ARTIFACT_FILES
    for name in names:
        if not (art / name).is_file():
            missing.append(str(art / name))
    return missing


def _preflight_needs(run_ids: list[str]) -> dict[str, object]:
    need_pure = False
    need_random = False
    pmnist_pure_ps: set[int] = set()
    pmnist_random_ps: set[int] = set()
    pfashion_ps: set[int] = set()

    for rid in run_ids:
        p = 14 if "_p14_" in rid else 28
        if is_random_conn_run_id(rid):
            need_random = True
            pmnist_random_ps.add(p)
        elif is_fashion_run_id(rid):
            need_pure = True
            pfashion_ps.add(p)
        else:
            need_pure = True
            pmnist_pure_ps.add(p)

    return {
        "pure": need_pure,
        "random": need_random,
        "pmnist_pure": pmnist_pure_ps,
        "pmnist_random": pmnist_random_ps,
        "pfashion": pfashion_ps,
    }


def run_extract(py: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    subprocess.run(
        [py, "-m", "cortical_v2_prep", "--config", str(PREP_CONFIG_PURE), "extract"],
        cwd=str(PREP_ROOT),
        env=env,
        check=True,
    )


def run_build_random_matched(py: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    subprocess.run(
        [
            py,
            "-m",
            "cortical_v2_prep",
            "build_random_matched",
            "--reference",
            str(artifacts_dir(ROOT)),
            "--output",
            str(artifacts_dir_random_matched(ROOT)),
        ],
        cwd=str(PREP_ROOT),
        env=env,
        check=True,
    )


def run_build_mnist_cache(py: str, p: int, *, fashion: bool = False) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    cmd = [
        py,
        "-m",
        "cortical_v2_prep",
        "--config",
        str(PREP_CONFIG_PURE),
        "build_mnist_cache",
        "--pixels-per-step",
        str(p),
    ]
    if fashion:
        cmd.extend(
            ["--dataset", "fashion_mnist", "--reuse-perm", str(artifacts_dir(ROOT) / "perm_784.pt")]
        )
    subprocess.run(cmd, cwd=str(PREP_ROOT), env=env, check=True)


def run_build_random_cache(py: str, p: int) -> None:
    env = {**os.environ, "PYTHONPATH": str(PREP_ROOT / "src")}
    subprocess.run(
        [
            py,
            "-m",
            "cortical_v2_prep",
            "--config",
            str(PREP_ROOT / "configs" / "h512_within_fixedk_random_matched.yaml"),
            "build_mnist_cache",
            "--pixels-per-step",
            str(p),
        ],
        cwd=str(PREP_ROOT),
        env=env,
        check=True,
    )


def preflight(
    run_ids: list[str],
    py: str,
    *,
    interactive: bool,
    auto_build: bool = False,
) -> bool:
    needs = _preflight_needs(run_ids)
    need_pure = bool(needs["pure"])
    need_random = bool(needs["random"])
    pmnist_pure: set[int] = set(needs["pmnist_pure"])  # type: ignore[arg-type]
    pmnist_random: set[int] = set(needs["pmnist_random"])  # type: ignore[arg-type]
    pfashion: set[int] = set(needs["pfashion"])  # type: ignore[arg-type]
    missing_msgs: list[str] = []

    if need_pure:
        missing_msgs.extend(_artifact_missing(artifacts_dir(ROOT), random_matched=False))
    if need_random:
        missing_msgs.extend(
            _artifact_missing(artifacts_dir_random_matched(ROOT), random_matched=True)
        )

    for p in sorted(pmnist_pure):
        cp = cache_path(p, ROOT)
        if not cp.is_file():
            missing_msgs.append(f"cache: {cp}")

    for p in sorted(pmnist_random):
        cp = artifacts_dir_random_matched(ROOT) / f"pmnist_cache_p{p}.pt"
        if not cp.is_file():
            missing_msgs.append(f"random-matched cache: {cp}")

    for p in sorted(pfashion):
        cp = fashion_cache_path(p, ROOT)
        if not cp.is_file():
            missing_msgs.append(f"fashion cache: {cp}")

    if not missing_msgs:
        return True

    print("Preflight — missing:")
    for m in missing_msgs:
        print(f"  {m}")

    if not interactive and not auto_build:
        print("Aborting (preflight failed). Use --build-artifacts, or --no-preflight.")
        return False

    if interactive and not auto_build:
        if not _prompt_yn("Create missing artifacts/caches for selected runs?"):
            return False
    elif not auto_build:
        return False

    pure_missing = need_pure and _artifact_missing(artifacts_dir(ROOT), random_matched=False)
    if pure_missing:
        print("Running cortical_v2_prep extract (H512_within_fixedk_pure)...")
        run_extract(py)

    # Fashion caches require perm_784.pt generated by an MNIST cache build.
    if pfashion and not (artifacts_dir(ROOT) / "perm_784.pt").is_file():
        if not pmnist_pure:
            pmnist_pure.add(28)

    for p in sorted(pmnist_pure):
        cp = cache_path(p, ROOT)
        if not cp.is_file():
            print(f"Building pmnist cache p={p}...")
            run_build_mnist_cache(py, p, fashion=False)

    if need_random and _artifact_missing(artifacts_dir_random_matched(ROOT), random_matched=True):
        print("Running build_random_matched...")
        run_build_random_matched(py)

    for p in sorted(pmnist_random):
        cp = artifacts_dir_random_matched(ROOT) / f"pmnist_cache_p{p}.pt"
        if not cp.is_file():
            print(f"Building random-matched pmnist cache p={p}...")
            run_build_random_cache(py, p)

    for p in sorted(pfashion):
        cp = fashion_cache_path(p, ROOT)
        if not cp.is_file():
            print(f"Building pfashion cache p={p}...")
            run_build_mnist_cache(py, p, fashion=True)

    return True


def scan_table(rows: list[dict], manifest_by_id: dict[str, dict]) -> list[dict]:
    table: list[dict] = []
    for i, r in enumerate(rows, start=1):
        rid = str(r["run_id"])
        audit = audit_run(rid, root=ROOT, manifest_row=manifest_by_id.get(rid))
        table.append(
            {
                "num": i,
                "run_id": rid,
                "group": r.get("group", audit.group),
                "phase": r.get("phase", ""),
                "p": r.get("p", r.get("pixels_per_step")),
                "status": audit.status,
                "val_acc": audit.val_acc,
                "path": audit.run_dir,
                "issues": audit.issues,
            }
        )
    return table


def print_table(table: list[dict]) -> None:
    n_ok = sum(1 for t in table if t["status"] == "complete")
    print(f"\nThesis suite: {n_ok}/{len(table)} audit-complete\n")
    print(f"{'#':>3}  {'status':10}  {'group':12}  p   run_id")
    print("-" * 95)
    for t in table:
        val = f"{t['val_acc']:.4f}" if t.get("val_acc") is not None else "  ---"
        print(
            f"{t['num']:3d}  {t['status']:10}  {t['group']:12}  {t['p']:<2}  {t['run_id']}  ({val})"
        )


def _print_background_monitor(log: Path, pid_file: Path) -> None:
    summary = GRID_DIR / "grid_summary.csv"
    errors = GRID_DIR / "grid_errors.log"
    print("\nTraining started in background (single sequential trainer process).")
    print(f"  PID file:  {pid_file}")
    print(f"  Log:       {log}")
    print("\nMonitor:")
    print(f"  tail -f {log}")
    if pid_file.is_file():
        print(f"  kill $(cat {pid_file})   # stop training")
    print(f"  cat {summary}")
    print(f"  cat {errors}")
    print("  python scripts/audit_thesis_runs.py --only <run_id>")


def train_sequential(
    py: str,
    run_ids: list[str],
    *,
    skip_complete: bool,
    skip_complete_dumb: bool,
    background: bool = False,
    device: str | None = None,
) -> int:
    """Train runs in one train_grid_manifest process (sequential runs inside, no parallel grids)."""
    if not run_ids:
        print("No runs selected for training.")
        return 0

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    log = GRID_DIR / "train.log"
    pid_file = GRID_DIR / "train.pid"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"}

    cmd = [
        py,
        "-u",
        str(TRAIN_SCRIPT),
        "--manifest",
        str(MANIFEST),
        "--grid-dir",
        str(GRID_DIR),
        "--only",
        ",".join(run_ids),
    ]
    if skip_complete:
        cmd.append("--skip-complete")
    elif skip_complete_dumb:
        cmd.append("--skip-complete-dumb")
    if device:
        cmd.extend(["--device", device])

    mode = "background" if background else "foreground"
    print(f"\nTraining {len(run_ids)} run(s) sequentially ({mode}, one GPU process):")
    print("  " + " ".join(cmd))
    print(f"  log: {log}")

    with log.open("a", encoding="utf-8") as fp:
        fp.write("\n" + ("=" * 72) + f"\nonly={','.join(run_ids)}\n")

    log_fp = log.open("a", encoding="utf-8")
    if background:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_fp.close()
        pid_file.write_text(str(proc.pid), encoding="utf-8")
        _print_background_monitor(log, pid_file)
        return 0

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
    finally:
        log_fp.close()
    if pid_file.is_file():
        pid_file.unlink(missing_ok=True)
    return int(proc.returncode)


def _ask_background() -> bool:
    return _prompt_yn("Run training in background (free this terminal)?", default_no=True)


def interactive_menu(table: list[dict], py: str, manifest_by_id: dict[str, dict]) -> int:
    while True:
        print_table(table)
        print("\n[A] Train ALL not audit-complete  |  [1,3,5] subset  |  [q] Quit")
        choice = input("Choice: ").strip()
        if choice.lower() in ("q", "quit", "exit"):
            return 0
        if choice.lower() in ("a", "all"):
            to_train = [t["run_id"] for t in table if t["status"] != "complete"]
            if not to_train:
                print("All runs audit-complete.")
                continue
            if not preflight(to_train, py, interactive=True):
                continue
            if _prompt_yn(f"Train {len(to_train)} run(s) (audit-skip trusted)?"):
                bg = _ask_background()
                return train_sequential(
                    py, to_train, skip_complete=True, skip_complete_dumb=False, background=bg
                )
            continue
        nums: list[int] = []
        for part in choice.replace(",", " ").split():
            try:
                nums.append(int(part))
            except ValueError:
                print(f"Invalid: {part}")
                nums = []
                break
        if not nums:
            continue
        by_num = {t["num"]: t for t in table}
        selected = [by_num[n] for n in nums if n in by_num]
        if len(selected) != len(nums):
            print("Some numbers out of range.")
            continue
        to_train = [t["run_id"] for t in selected if t["status"] != "complete"]
        forced = [t["run_id"] for t in selected if t["status"] == "complete"]
        if forced and not to_train:
            if _prompt_yn(f"Selected {len(forced)} audit-complete run(s). Force retrain?"):
                to_train = [t["run_id"] for t in selected]
            else:
                continue
        elif forced and to_train:
            print(f"Note: skipping audit-complete: {', '.join(forced)}")
        if not to_train:
            print("Nothing to train.")
            continue
        if not preflight(to_train, py, interactive=True):
            continue
        if _prompt_yn(f"Train {len(to_train)} run(s)?"):
            bg = _ask_background()
            return train_sequential(
                py, to_train, skip_complete=True, skip_complete_dumb=False, background=bg
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Thesis H512 reproduction suite.")
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--audit", action="store_true", help="Run full audit and exit.")
    p.add_argument("--regen-manifest", action="store_true")
    p.add_argument("--no-preflight", action="store_true")
    p.add_argument(
        "--build-artifacts",
        action="store_true",
        help="Build missing artifacts/caches without prompting (non-interactive).",
    )
    p.add_argument(
        "--prep-only",
        action="store_true",
        help="Build missing artifacts/caches for selected runs non-interactively and exit.",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override passed to train_grid_manifest.py (e.g. cuda, mps, auto, cpu).",
    )
    p.add_argument("--train", action="store_true", help="Train selected runs (sequential).")
    p.add_argument(
        "--background",
        "-b",
        action="store_true",
        help="With --train: detach process and print monitor commands.",
    )
    p.add_argument(
        "--foreground",
        action="store_true",
        help="With --train: block terminal until done (default).",
    )
    p.add_argument("--all", action="store_true", help="All thesis runs (with --train).")
    p.add_argument("--only", type=str, default=None)
    p.add_argument("--group", type=str, default=None, help="final,fashion,trainaug,random_conn")
    p.add_argument(
        "--no-skip-complete",
        action="store_true",
        help="Retrain even audit-complete runs (no --skip-complete).",
    )
    p.add_argument(
        "--skip-complete-dumb",
        action="store_true",
        help="Skip on best_model.pt only (legacy; not recommended).",
    )
    args = p.parse_args(argv)

    py = _find_python()

    if args.regen_manifest:
        subprocess.run([py, str(BUILD_MANIFEST)], cwd=str(ROOT), check=True)

    if not MANIFEST.is_file():
        print(f"Missing {MANIFEST}; building...")
        subprocess.run([py, str(BUILD_MANIFEST)], cwd=str(ROOT), check=True)

    all_rows, manifest_by_id = _load_manifest()
    run_ids = _select_run_ids(
        only=args.only,
        group=args.group,
        train_all=args.all,
        all_rows=all_rows,
    )

    if args.audit:
        cmd = [py, str(AUDIT_SCRIPT)]
        if args.only:
            cmd.extend(["--only", args.only])
        elif args.group:
            cmd.extend(["--group", args.group])
        return subprocess.run(cmd, cwd=str(ROOT)).returncode

    table = scan_table(
        [r for r in all_rows if str(r["run_id"]) in set(run_ids)]
        if (args.only or args.group)
        else all_rows,
        manifest_by_id,
    )

    if args.scan_only:
        print_table(table)
        return 0

    if args.prep_only:
        ok = preflight(run_ids, py, interactive=False, auto_build=True)
        return 0 if ok else 3

    if args.train:
        if not args.no_preflight:
            ok = preflight(
                run_ids,
                py,
                interactive=not args.build_artifacts,
                auto_build=args.build_artifacts,
            )
            if not ok and not args.build_artifacts:
                if not _prompt_yn("Preflight failed. Continue without building artifacts?"):
                    return 3
            elif not ok:
                return 3
        if args.background and args.foreground:
            print("error: use only one of --background or --foreground", file=sys.stderr)
            return 2
        skip = not args.no_skip_complete
        return train_sequential(
            py,
            run_ids,
            skip_complete=skip and not args.skip_complete_dumb,
            skip_complete_dumb=args.skip_complete_dumb,
            background=args.background,
            device=args.device,
        )

    return interactive_menu(table, py, manifest_by_id)


if __name__ == "__main__":
    raise SystemExit(main())

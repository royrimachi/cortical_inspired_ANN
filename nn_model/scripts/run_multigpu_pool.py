#!/usr/bin/env python3
"""Dynamic multi-GPU worker pool for running thesis-suite runs inside one Slurm job."""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from nn_model.manifest_paths import resolve_manifest_path  # noqa: E402
from nn_model.thesis_audit import audit_run  # noqa: E402
from train_grid_manifest import (  # noqa: E402
    DEFAULT_GRID_DIR,
    DEFAULT_MANIFEST,
    _estimated_run_weight,
    _parse_indices_spec,
)

TRAIN_SCRIPT = SCRIPTS_DIR / "train_grid_manifest.py"


def detect_gpu_ids(gpus_arg: str | None = None) -> list[str]:
    """Return list of GPU identifiers allocated to this process."""
    if gpus_arg is not None and gpus_arg.strip():
        return [g.strip() for g in gpus_arg.split(",") if g.strip()]

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd.lower() not in ("nodevfiles", "none", "-1"):
        return [g.strip() for g in cvd.split(",") if g.strip()]

    import torch

    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [str(i) for i in range(n)]


def order_runs_heaviest_first(indexed_runs: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Order runs by descending estimated runtime weight so long jobs start first."""
    return sorted(
        indexed_runs,
        key=lambda item: (-_estimated_run_weight(item[1]), item[0]),
    )


def _default_threads_per_worker(num_workers: int) -> int:
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 4)
    return max(1, cpus // max(1, num_workers))


def run_pool(
    *,
    manifest_path: Path,
    grid_dir: Path,
    log_dir: Path,
    indices: str | None = None,
    gpus: str | None = None,
    threads_per_worker: int | None = None,
    force_retrain: bool = False,
    require_cuda: bool = False,
    dry_run: bool = False,
    python_bin: str | None = None,
) -> int:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_runs = list(payload["runs"])

    if indices is not None:
        parsed = _parse_indices_spec(indices, len(manifest_runs))
        selected = [(idx, manifest_runs[idx]) for idx in parsed]
    else:
        selected = list(enumerate(manifest_runs))

    gpu_ids = detect_gpu_ids(gpus)
    if not dry_run and require_cuda:
        import torch

        if not gpu_ids or not torch.cuda.is_available():
            print(
                f"error: --require-cuda specified but no CUDA GPUs available "
                f"(gpu_ids={gpu_ids}, torch={torch.__version__}, cuda={torch.version.cuda})",
                file=sys.stderr,
            )
            return 4

    already_complete: list[tuple[int, dict]] = []
    pending: list[tuple[int, dict]] = []
    for idx, row in selected:
        rid = str(row["run_id"])
        if not force_retrain:
            audit = audit_run(rid, root=ROOT, manifest_row=row)
            if audit.skip_training:
                already_complete.append((idx, row))
                continue
        pending.append((idx, row))

    ordered_pending = order_runs_heaviest_first(pending)
    n_workers = min(max(1, len(gpu_ids)), max(1, len(ordered_pending)))
    active_gpus = gpu_ids[:n_workers] if gpu_ids else ["cpu"]
    threads = threads_per_worker or _default_threads_per_worker(len(active_gpus))

    print(
        f"Multi-GPU pool: selected={len(selected)}, already_complete={len(already_complete)}, "
        f"pending={len(ordered_pending)}, workers={len(active_gpus)} ({','.join(active_gpus)}), "
        f"threads_per_worker={threads}",
        flush=True,
    )

    if dry_run:
        for idx, row in ordered_pending:
            print(f"  [w={_estimated_run_weight(row)}] [{idx:02d}] {row['run_id']}")
        return 0

    if not ordered_pending:
        print("All selected runs are already audit-complete; nothing to train.", flush=True)
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    py = python_bin or sys.executable

    work_q: queue.Queue[tuple[int, dict]] = queue.Queue()
    for item in ordered_pending:
        work_q.put(item)

    print_lock = threading.Lock()
    results_lock = threading.Lock()
    procs_lock = threading.Lock()
    active_procs: set[subprocess.Popen[bytes]] = set()
    stop_event = threading.Event()
    results: list[tuple[int, str, int, float]] = []

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_stop(signum: int, _frame: object) -> None:
        stop_event.set()
        with print_lock:
            print(f"Received signal {signum}; terminating active workers...", flush=True)
        with procs_lock:
            for proc in list(active_procs):
                try:
                    proc.terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    t_pool_start = time.monotonic()

    def _worker(gpu_id: str) -> None:
        while not stop_event.is_set():
            try:
                idx, row = work_q.get_nowait()
            except queue.Empty:
                return

            rid = str(row["run_id"])
            run_log = log_dir / f"run_{idx:02d}_{rid}.log"
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
                "OPENBLAS_NUM_THREADS": str(threads),
                "NUMEXPR_NUM_THREADS": str(threads),
                "PYTHONUNBUFFERED": "1",
            }
            if gpu_id != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            cmd = [
                py,
                "-u",
                str(TRAIN_SCRIPT),
                "--manifest",
                str(manifest_path),
                "--grid-dir",
                str(grid_dir),
                "--index",
                str(idx),
                "--shard-output",
            ]
            if require_cuda:
                cmd.append("--require-cuda")
            if force_retrain:
                cmd.append("--force-retrain")
            else:
                cmd.append("--skip-complete")

            with print_lock:
                print(
                    f"[GPU {gpu_id}] START [{idx:02d}] {rid} -> {run_log.name}",
                    flush=True,
                )

            t0 = time.monotonic()
            rc = 1
            try:
                with run_log.open("w", encoding="utf-8") as log_fp:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(ROOT),
                        env=env,
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                    )
                    with procs_lock:
                        active_procs.add(proc)
                    try:
                        rc = int(proc.wait())
                    finally:
                        with procs_lock:
                            active_procs.discard(proc)
            finally:
                elapsed = time.monotonic() - t0
                rem = work_q.qsize()
                with results_lock:
                    results.append((idx, rid, rc, elapsed))
                with print_lock:
                    print(
                        f"[GPU {gpu_id}] DONE  [{idx:02d}] {rid} "
                        f"(rc={rc}, elapsed={elapsed:.1f}s, queued={rem})",
                        flush=True,
                    )
                work_q.task_done()

    worker_threads = [
        threading.Thread(target=_worker, args=(gid,), daemon=False, name=f"gpu-{gid}")
        for gid in active_gpus
    ]
    try:
        for t in worker_threads:
            t.start()
        for t in worker_threads:
            t.join()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    total_elapsed = time.monotonic() - t_pool_start
    succeeded = [r for r in results if r[2] == 0]
    failed = [r for r in results if r[2] != 0]

    print(
        f"\nPool finished in {total_elapsed:.1f}s: "
        f"succeeded={len(succeeded)}, failed={len(failed)}, "
        f"pre_skipped={len(already_complete)}",
        flush=True,
    )
    if failed:
        print("Failed runs:", file=sys.stderr)
        for idx, rid, rc, _ in sorted(failed):
            print(f"  [{idx:02d}] {rid} (rc={rc})", file=sys.stderr)

    return 0 if (not failed and not stop_event.is_set()) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--grid-dir", type=Path, default=DEFAULT_GRID_DIR)
    p.add_argument(
        "--log-dir",
        type=Path,
        default=ROOT.parent / "slurm" / "logs" / "runs",
    )
    p.add_argument("--indices", type=str, default=None)
    p.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU IDs (default: CUDA_VISIBLE_DEVICES or all CUDA GPUs).",
    )
    p.add_argument("--threads-per-worker", type=int, default=None)
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    return run_pool(
        manifest_path=resolve_manifest_path(args.manifest, nn_root=ROOT),
        grid_dir=resolve_manifest_path(args.grid_dir, nn_root=ROOT),
        log_dir=args.log_dir.expanduser().resolve(),
        indices=args.indices,
        gpus=args.gpus,
        threads_per_worker=args.threads_per_worker,
        force_retrain=args.force_retrain,
        require_cuda=args.require_cuda,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())

# Running the Thesis Suite on the `merit` Slurm Cluster

This guide covers reproducing the **45-run H512 thesis suite** on the `merit` Slurm GPU cluster while keeping local Apple Silicon (Metal/MPS) development working out of the box.

## Cluster Hardware, QOS Limits & CUDA Environment

Confirmed `merit` cluster configuration:

| Node | GPUs | Cores / Socket | Notes |
|---|---|---|---|
| `merit-gpu1` | 4× NVIDIA RTX 5000 Ada (32 GiB) | 16 | Driver `580.196.07` (CUDA 13.0 ceiling) |
| `merit-gpu2` | 1× NVIDIA RTX 4080 | 16 | Single-GPU node |
| `merit-gpu3` | 1× NVIDIA RTX 4080 | 16 | Single-GPU node |

| QOS | `MaxSubmitPU` | `MaxJobsPU` | `MaxWall` |
|---|---|---|---|
| `normal` | `1` | `1` | `12:00:00` |

Because `normal` allows **only 1 submitted/running Slurm job at a time** (`MaxSubmitPU=1, MaxJobsPU=1`) with a **12-hour walltime** (`MaxWall=12:00:00`), [`slurm/submit_thesis_suite.sh`](../slurm/submit_thesis_suite.sh) defaults to **single-job multi-GPU mode** ([`slurm/00_all_in_one.sbatch`](../slurm/00_all_in_one.sbatch)).

- **PyTorch CUDA wheels (`cu126`)**: Root [`pyproject.toml`](../pyproject.toml) pins `torch>=2.14,<2.15` and `torchvision>=0.29,<0.30` and maps Linux installs to `https://download.pytorch.org/whl/cu126` (`torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`). This is compatible with Driver `580.196.07` (CUDA 13.0) and any CUDA 12.6+ driver on `merit-gpu2`/`merit-gpu3`.
- **No `uv` lock contention**: Compute jobs call `.venv/bin/python` directly instead of `uv run`.

## Pipeline Architecture (Single-Job Multi-GPU)

```text
Login node (online)         1 Slurm Job: slurm/00_all_in_one.sbatch (--gres=gpu:4, --cpus-per-task=8, --time=12:00:00)
slurm/setup_env.sh  ─────▶  ├── Stage 0: Prep & verify (CPU, skipped if --skip-prep)
• uv sync (cu126)           ├── Stage 1: nn_model/scripts/run_multigpu_pool.py
• download MNIST &          │            • 4 GPU workers (CUDA_VISIBLE_DEVICES=0, 1, 2, 3)
  Fashion-MNIST raw         │            • Heaviest-first dynamic queue (BIO p=14 -> BIO p=28 -> ART)
                            │            • Per-run logs + atomic shards + --skip-complete
                            └── Stage 2: Finalize, audit 45/45, reference diff, export tables & figures (GPU 0)
```

Each worker pins one run to one GPU via `CUDA_VISIBLE_DEVICES`, caps `OMP_NUM_THREADS` / `MKL_NUM_THREADS`, writes per-run logs to `slurm/logs/runs_<jobid>/`, and writes atomic shards to `nn_model/runs/grids/thesis_suite/task_results/<run_id>.json`. Stage 2 merges all shards, snapshots and compares against the committed reference values in [`nn_model/docs/generated/results_synthesis/tables.tex`](../nn_model/docs/generated/results_synthesis/tables.tex), and writes `nn_model/runs/grids/thesis_suite/reproduction_comparison.md`.

## 1. One-Time Login Node Setup

Run on the Slurm login node (which has internet access):

```bash
cd /path/to/cortical_inspired_ANN
./slurm/setup_env.sh
```

This runs `uv sync --all-packages` (installing Linux `cu126` PyTorch), pre-downloads raw MNIST and Fashion-MNIST into `cortical_v2_prep/data/`, and runs the fast unit test suite.

## 2. Run a 1-GPU Smoke Test

Validate CUDA execution, offline prep, and Stage 0–2 inside 1 Slurm job (1 GPU, 1h walltime, baseline index `17`):

```bash
./slurm/submit_thesis_suite.sh --smoke
```

Monitor `slurm/logs/suite_<jobid>.out` and `slurm/logs/runs_<jobid>/run_17_*.log`. Confirm the log prints `CUDA ready: ...` with an RTX 5000 Ada or RTX 4080.

## 3. Launch the Full 45-Run Suite

Submits **1 Slurm job** requesting `--gres=gpu:4 --cpus-per-task=8 --time=12:00:00` (runs on `merit-gpu1` across all 4 RTX 5000 Ada GPUs):

```bash
./slurm/submit_thesis_suite.sh --skip-prep
# Or include Stage 0 prep in the same job if you skipped --smoke:
./slurm/submit_thesis_suite.sh
```

Useful options:

```bash
# Use 2 GPUs or 1 GPU instead (e.g., if merit-gpu1 is busy or QOS caps GPUs per job)
./slurm/submit_thesis_suite.sh --gpus 1 --skip-prep
./slurm/submit_thesis_suite.sh --gpus 2 --skip-prep

# Run only one group (final, fashion, trainaug, random_conn, variants, elman_pc)
./slurm/submit_thesis_suite.sh --group fashion

# Print exact sbatch command without submitting
./slurm/submit_thesis_suite.sh --dry-run

# Inspect worker queue ordering locally
.venv/bin/python nn_model/scripts/run_multigpu_pool.py --gpus 0,1,2,3 --dry-run

# Inspect manifest index -> run_id mapping
.venv/bin/python nn_model/scripts/train_grid_manifest.py --print-manifest-table
```

*(For clusters with `MaxSubmitPU > 1`, `--multi-job [--shards N | --per-run]` is also available to chain separate `01_prep` → `02_train_array` → `03_postprocess` jobs.)*

## 4. Monitor & Resume After Walltime / Failure

```bash
squeue -u "$USER"
tail -f slurm/logs/suite_<JOB_ID>.out
sacct -j <JOB_ID> --format=JobID,JobName%20,NodeList,State,Elapsed,ExitCode
```

Because every completed run saves its checkpoint and `audit_run` passes independently, if the 12-hour `MaxWall` expires before all 45 runs finish, simply re-submit **only** the missing/untrusted runs in 1 new job:

```bash
./slurm/submit_thesis_suite.sh --retry-missing --skip-prep
```

### Unattended Multi-Wave Execution (`tmux` + `watch_and_resume.sh`)

Because `normal` QOS enforces `MaxSubmitPU=1` and `MaxJobsPU=1`, Slurm does not allow queuing multiple `sbatch` jobs in `squeue` at the same time (even with `--dependency`). If you want fully unattended execution across 12-hour walltime boundaries (for example when running with `--gpus 1` or if 45 runs take >12h), run [`slurm/watch_and_resume.sh`](../slurm/watch_and_resume.sh) inside `tmux` or `screen` on the **login node**:

```bash
tmux new -s thesis
cd /path/to/cortical_inspired_ANN
./slurm/watch_and_resume.sh --gpus 4
# Or on a single-GPU node (e.g. merit-gpu3):
./slurm/watch_and_resume.sh --gpus 1 --max-waves 8
```

- `slurm/00_all_in_one.sbatch` requests `#SBATCH --signal=B:TERM@300`, so 5 minutes before the 12h cutoff the pool stops cleanly and Stage 2 flushes `grid_summary.csv` and `reproduction_comparison.md`.
- `watch_and_resume.sh` blocks via `sbatch --wait` (only **1** job ever in `squeue`), waits for completion, counts audit-complete runs, and automatically submits the next wave for only the remaining runs until `45/45` are complete.
- **Safety guards**: aborts immediately if a wave makes `0` progress (prevents infinite retry loops) and enforces `--max-waves` (default `6`).

## 5. Review Reproduction Results

After Stage 2 finishes, inspect:

- `nn_model/runs/grids/thesis_suite/reproduction_comparison.md` (side-by-side reference vs. reproduced `best_val_acc` across all thesis tables)
- `nn_model/runs/grids/thesis_suite/audit_report.json` (expects 45/45 `complete`)
- `nn_model/runs/grids/thesis_suite/grid_summary.csv`
- `nn_model/docs/generated/results_synthesis/tables.tex`
- `nn_model/docs/generated/h512_progress/*.tex`
- Figures in `../memoria/figures/` (if sibling `memoria/` exists) or `nn_model/docs/figures/thesis_suite/` (overridable via `THESIS_FIGURES_OUT`).

## Local Apple Silicon (M5 / Metal MPS) Testing

On macOS (`sys_platform != 'linux'`), `uv sync --all-packages` installs PyTorch `2.14.1` with Metal (`MPS`) enabled. Both `nn_model_biological` and `nn_model_artificial` support `--device mps` (or `--device auto`):

```bash
cd nn_model
uv run python scripts/run_thesis_suite.py \
  --only art_gru_H512_p28_B11951 --train --build-artifacts --device mps
```

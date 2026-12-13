# Running the Thesis Suite on the `merit` Slurm Cluster

This guide covers reproducing the **45-run H512 thesis suite** in parallel across the `merit` Slurm GPU cluster while keeping local Apple Silicon (Metal/MPS) development working out of the box.

## Cluster Hardware & CUDA Environment

Based on the `merit` partition layout:

| Node | GPUs | Cores / Socket | Notes |
|---|---|---|---|
| `merit-gpu1` | 4× NVIDIA RTX 5000 Ada (32 GiB) | 16 | Driver `580.196.07` (CUDA 13.0 ceiling) |
| `merit-gpu2` | 1× NVIDIA RTX 4080 | 16 | Single-GPU node |
| `merit-gpu3` | 1× NVIDIA RTX 4080 | 16 | Single-GPU node |

- **PyTorch CUDA wheels (`cu126`)**: Root [`pyproject.toml`](../pyproject.toml) pins `torch>=2.14,<2.15` and `torchvision>=0.29,<0.30` and maps Linux installs to `https://download.pytorch.org/whl/cu126` (`torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`). This is compatible with Driver `580.196.07` (CUDA 13.0) and any CUDA 12.6+ driver on `merit-gpu2`/`merit-gpu3`. (PyPI `torch 2.15.0` bundles CUDA 13.2, which exceeds Driver 580.)
- **CPU packing**: Each training task requests `--gres=gpu:1 --cpus-per-task=2` and sets `OMP_NUM_THREADS=2` / `MKL_NUM_THREADS=2`, allowing all 4 GPUs on `merit-gpu1` (16 cores) to run concurrently without CPU starvation.
- **No `uv` lock contention**: Compute jobs call `.venv/bin/python` directly instead of `uv run`.

## Pipeline Architecture

```text
Login node (online)         Stage 0 (CPU, offline)       Stage 1 (GPU Array, offline)        Stage 2 (1 GPU, offline)
slurm/setup_env.sh  ─────▶  slurm/01_prep.sbatch  ─ok─▶  slurm/02_train_array.sbatch  ─any─▶ slurm/03_postprocess.sbatch
• uv sync (cu126)           • run_thesis_suite.py        • --array=0-44%6                    • finalize_thesis_suite.py
• download MNIST &            --all --prep-only          • --index $SLURM_ARRAY_TASK_ID      • audit_thesis_runs.py (45/45)
  Fashion-MNIST raw         • cortical-v2-prep verify    • --shard-output --require-cuda     • compare / export tables & figs
```

Each task writes its own shard (`nn_model/runs/grids/thesis_suite/task_results/<run_id>.json` and `task_errors/<run_id>.log`) so parallel tasks never race on `grid_summary.csv`. Stage 2 merges all shards, snapshots and compares against the committed reference values in [`nn_model/docs/generated/results_synthesis/tables.tex`](../nn_model/docs/generated/results_synthesis/tables.tex), and writes `nn_model/runs/grids/thesis_suite/reproduction_comparison.md`.

## 1. One-Time Login Node Setup

Run on the Slurm login node (which has internet access):

```bash
cd /path/to/cortical_inspired_ANN
./slurm/setup_env.sh
```

This runs `uv sync --all-packages` (installing Linux `cu126` PyTorch), pre-downloads raw MNIST and Fashion-MNIST into `cortical_v2_prep/data/`, and runs the fast unit test suite.

## 2. Run a 1-GPU Smoke Test

Validate CUDA execution, offline prep, and Slurm job chaining with a single baseline run (`gru_bio_H512_p28_fixedk_pure_builtin_baseline`, manifest index `17`):

```bash
./slurm/submit_thesis_suite.sh --smoke
```

Check `slurm/logs/prep_<jobid>.out`, `slurm/logs/train_<jobid>_17.out`, and `slurm/logs/post_<jobid>.out`. Confirm the training log prints `CUDA ready: ...` with an RTX 5000 Ada or RTX 4080.

## 3. Launch the Full 45-Run Suite

If you already ran `--smoke` (so prep artifacts and caches are built), you can skip prep or let it verify in seconds:

```bash
./slurm/submit_thesis_suite.sh --skip-prep
# Or full 3-stage pipeline from scratch:
./slurm/submit_thesis_suite.sh
```

Useful options:

```bash
# Limit or raise concurrent GPU tasks (default: 6)
./slurm/submit_thesis_suite.sh --max-concurrent 4

# Run only one group (final, fashion, trainaug, random_conn, variants, elman_pc)
./slurm/submit_thesis_suite.sh --group fashion

# Print sbatch commands without submitting
./slurm/submit_thesis_suite.sh --dry-run

# Inspect manifest index -> run_id mapping
.venv/bin/python nn_model/scripts/train_grid_manifest.py --print-manifest-table
```

## 4. Monitor & Resume Failed / Timed-Out Tasks

```bash
squeue -u "$USER"
sacct -j <TRAIN_JOB_ID> --format=JobID,JobName%20,NodeList,State,Elapsed,ExitCode
ls -la slurm/logs/
```

If any tasks fail or hit walltime, re-submit **only** the missing/untrusted runs:

```bash
./slurm/submit_thesis_suite.sh --retry-missing --skip-prep --train-time 12:00:00
```

Already-complete runs are also skipped automatically by `--skip-complete`.

## 5. Review Reproduction Results

After `03_postprocess.sbatch` finishes, inspect:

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

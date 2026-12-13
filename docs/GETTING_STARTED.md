# Getting started — Part I (end-to-end)

Linear path from blueprint data to a trained V2 p-MNIST model. The repo root for git is **`PartI/`**.

## Overview

| Step | Package | Environment | Output |
|------|---------|-------------|--------|
| 0 | (optional) | `brain_extract` | SONATA → `data/generated/prod-run/*.csv` |
| 1 | `cortical_v2_prep` | `parti_nn` or venv + pip | `artifacts/topology.pt`, `pmnist_cache_p28.pt` |
| 2 | `nn_model` | `parti_nn` | `runs/.../metrics.csv`, `best_model.pt` |

**Already in git (small):** [`brain_data_extraction/data/generated/prod-run/`](../brain_data_extraction/data/generated/prod-run/) — `biological_blueprint.csv`, `membrane_tau_ms.json`, matrices. Skip step 0 unless you re-extract.

**Not in git:** `O1_data.xz` (~49 GB), `cortical_v2_prep/artifacts/`, `nn_model/runs/`, checkpoints.

## Environments

### uv (recommended on macOS)

The repo root is a uv workspace; one environment covers extraction, prep, and training.

```bash
uv sync --all-packages     # creates .venv and installs all three components + dev tools
uv run pre-commit install
```

If you prefer separate conda environments (e.g. Linux/CUDA), use the commands below.

### conda

```bash
# Extraction (optional full SONATA pipeline)
cd brain_data_extraction && conda env create -f environment.yml && conda activate brain_extract

# Training / prep / tests
cd nn_model && conda env create -f environment.yml && conda activate parti_nn
cd ../cortical_v2_prep && pip install -e .
cd ../nn_model && pip install -e . --no-deps
```

Do **not** mix `brain_extract` and `parti_nn` for PyTorch training.

## Step 0 — Blueprint extraction (optional)

Notebook: [`brain_data_extraction/notebooks/01_getting_started.ipynb`](../brain_data_extraction/notebooks/01_getting_started.ipynb)

Quick check that prod-run exists:

```bash
ls brain_data_extraction/data/generated/prod-run/biological_blueprint.csv
```

Re-extract (requires `brain_extract` + O1 circuit on disk):

```bash
conda activate brain_extract
python brain_data_extraction/scripts/extract_production_matrices.py --help
```

## Step 1 — V2 prep (topology + p-MNIST cache)

Notebook: [`cortical_v2_prep/notebooks/00_getting_started.ipynb`](../cortical_v2_prep/notebooks/00_getting_started.ipynb)

```bash
conda activate parti_nn
cd cortical_v2_prep
pip install -e .
cortical-v2-prep extract
cortical-v2-prep build_mnist_cache --pixels-per-step 28
cortical-v2-prep verify
```

Expect: `artifacts/pmnist_cache_p28.pt`, `artifacts/topology.pt`, `artifacts/w_bio_blocks.pt`.

## Step 2 — Train and evaluate V2

Notebook: [`nn_model/notebooks/00_getting_started_biological.ipynb`](../nn_model/notebooks/00_getting_started_biological.ipynb)

Smoke (2 epochs):

```bash
conda activate parti_nn
cd nn_model
./run_tests.sh
PYTHONPATH=src python scripts/train_grid_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/getting_started_smoke \
  --pixels-per-step 28 --device cuda --epochs 2 --only P28_Base
```

Eval:

```bash
PYTHONPATH=src python scripts/eval_bio_pmnist.py \
  --run-dir runs/getting_started_smoke/<EXP_...> --batch-size 128
```

Full thesis grid: see [`nn_model/docs/biological_experiments.md`](../nn_model/docs/biological_experiments.md).

## Environment variables

| Variable | Purpose |
|----------|---------|
| `PARTI_BLUEPRINT_CSV` | Override blueprint CSV path |
| `CORTICAL_V2_PREP_ROOT` | Override prep `artifacts/` parent |
| `PARTI_TAU_M_JSON` | Membrane τ JSON for leak α |
| `PARTI_MNIST_ROOT` | Raw MNIST cache root for building p-MNIST |

## Tests

```bash
conda activate parti_nn
cd nn_model && ./run_tests.sh
cd ../brain_data_extraction && pytest tests/ -q
cd ../cortical_v2_prep && pytest tests/ -q
```

## Notebooks (analysis, after training)

| Notebook | Role |
|----------|------|
| `cortical_v2_prep/notebooks/01_artifact_review.ipynb` | Topology / W_bio QA |
| `nn_model/notebooks/03_run_dashboard.ipynb` | Training curves, plasticity |
| `nn_model/notebooks/04_pmnist_eval.ipynb` | Test metrics, spot-check |
| `nn_model/notebooks/05_bio_vs_artificial.ipynb` | GRU baseline comparison |

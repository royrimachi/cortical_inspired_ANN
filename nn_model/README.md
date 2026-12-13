# `nn_model` — biological cortical models and fair benchmark

PyTorch package for **cortical p-MNIST** (GRU-bio / RNN-bio) with parameter-matched **artificial** baselines and a **benchmark** orchestration layer.

## Environment

| Environment | Purpose |
|-------------|---------|
| **`parti_nn`** | This package: PyTorch, pytest, training. [`environment.yml`](environment.yml) |
| **`bbp_env`** | Extraction only — do not run `nn_model` tests here. |

## Packages (`src/`)

| Package | Role |
|---------|------|
| **`nn_model_biological`** | Cortical GRU-bio (`gru_bio`) and RNN-bio (`rnn_bio`); training CLI: `python -m nn_model_biological.train` |
| **`nn_model_artificial`** | Dense GRU/RNN baselines (isolated from biological code) |
| **`nn_model.benchmark`** | Fair bio vs artificial suites, parameter ledger |
| **`nn_model`** | Shared `tau_config`, `topology` helpers |

## Docs

| Topic | Doc |
|-------|-----|
| Reader index (repo root) | [`../docs/READER_MAP.md`](../docs/READER_MAP.md) |
| Getting started | [`../docs/GETTING_STARTED.md`](../docs/GETTING_STARTED.md) |
| Training / grids | [`docs/biological_experiments.md`](docs/biological_experiments.md) |
| Methodology | [`docs/biological_methodology_index.md`](docs/biological_methodology_index.md) |
| RNN-bio | [`docs/rnn_bio_design.md`](docs/rnn_bio_design.md) |
| Fair benchmark | [`docs/bio_art_benchmark.md`](docs/bio_art_benchmark.md) |
| Artificial GRU | [`docs/artificial_gru_benchmark.md`](docs/artificial_gru_benchmark.md) |

Notebook: [`notebooks/00_getting_started_biological.ipynb`](notebooks/00_getting_started_biological.ipynb).

Prep: [`../cortical_v2_prep/`](../cortical_v2_prep/). Outputs: [`runs/`](runs/) (gitignored).

## Setup

```bash
cd PartI/nn_model
conda env create -f environment.yml   # once
conda activate parti_nn
pip install -e . --no-deps
```

## Tests

```bash
./run_tests.sh
```

With the fast selection (`-m "not slow"`) expect **106 passed**, **22 skipped**, **3 deselected**. The optional ledger/Elman tests skip when a local `runs/benchmark/refs.json` is absent.

## Example: thesis suite (scan)

```bash
bash scripts/run_thesis_suite.sh
python scripts/run_thesis_suite.py --scan-only
python scripts/discover_runs.py
```

## Scripts (curated)

| Script | Purpose |
|--------|---------|
| `run_thesis_suite.sh`, `run_thesis_suite.py` | Thesis suite (45 runs) |
| `discover_runs.py`, `audit_thesis_runs.py` | Filesystem discovery + audit |
| `export_results_synthesis_tables.py` | LaTeX tables for thesis results |
| `eval_bio_pmnist.py`, `eval_thesis_grid.py` | Evaluation |
| `run_bio_art_benchmark.py`, `compare_bio_artificial.py` | Fair benchmark |
| `train_artificial_baseline.py`, `train_artificial_gru_pmnist.py` | Art baselines |
| `gatekeeper_elman_sweep.py` | RNN-bio overfit sweep |

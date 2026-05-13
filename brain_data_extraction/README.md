# Brain data extraction (SONATA / Blue Brain O1)

This package contains **all circuit-data processing** for Part I: SONATA audits, edge streaming, pathway aggregation (HLL), blueprint CSVs, and blueprint figures. It is intentionally **separate** from [`../nn_model/`](../nn_model/) so that:

- **Extraction environment** — BluePySnap, HDF5, and BBP-aligned pins live in one conda env (`brain_extract`, see `environment.yml`). Do not install PyTorch here.
- **Model environment** — PyTorch and `pytest` for `nn_model` live in `parti_nn` (see `nn_model/environment.yml`).

## Layout

| Path | Role |
|------|------|
| `scripts/` | CLIs (`extract_production_matrices.py`, `visualize_blueprint.py`, …), `sonata_extraction/`, `mock_extraction/` |
| `data/external/` | Large circuit assets (SONATA layout; often gitignored or LFS) |
| `data/generated/` | Extraction outputs (`biological_blueprint.csv`, matrices, logs) — **not** committed by default |
| `data/raw/` | Optional staging for upstream drops |
| `plots/` | Heatmaps and sanity figures from `visualize_blueprint.py` |
| `docs/` | Topology and design notes that reference extraction outputs |

Repository root keeps only **`nn_model/`** (downstream ANN) and **`brain_data_extraction/`** (this tree) plus top-level `README.md` / `.gitignore`.

## Environment (`brain_extract`)

One-time:

```bash
cd brain_data_extraction
conda env create -f environment.yml
conda activate brain_extract
```

Smoke:

```bash
python -c "import bluepysnap; print('bluepysnap', bluepysnap.__version__)"
```

If you already use a legacy env named `bbp_env` with the same stack, you may keep it; this file defines the **canonical** env name for new clones.

## Common commands

From repo root (`PartI/`):

```bash
conda activate brain_extract
python brain_data_extraction/scripts/extract_production_matrices.py --help
python brain_data_extraction/scripts/visualize_blueprint.py
```

Outputs default to `brain_data_extraction/data/generated/` (see `sonata_extraction/extraction.py`).

## Downstream

The ANN package reads the blueprint under `brain_data_extraction/data/generated/prod-run/` by default (`nn_model` `config.default_blueprint_path`).

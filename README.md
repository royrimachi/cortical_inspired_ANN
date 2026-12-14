# Brain-inspired NN

Three code trees plus shared prod-run tables. **Start here:** [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) · **Navigation:** [`docs/READER_MAP.md`](docs/READER_MAP.md).

| Tree | Purpose | Environment |
|------|---------|-------------|
| [`brain_data_extraction/`](brain_data_extraction/) | SONATA / BluePySnap extraction → blueprint CSVs | `brain_extract` ([`environment.yml`](brain_data_extraction/environment.yml)) |
| [`cortical_v2_prep/`](cortical_v2_prep/) | Topology + p-MNIST caches (`artifacts/`, gitignored) | `parti_nn` + `pip install -e .` |
| [`nn_model/`](nn_model/) | GRU-bio / RNN-bio, artificial baselines, fair benchmark | `parti_nn` ([`environment.yml`](nn_model/environment.yml)) |

Do **not** install PyTorch into `brain_extract`, and do **not** run `nn_model` training inside `brain_extract`.

**Committed:** source, tests, docs, notebooks, `brain_data_extraction/data/generated/prod-run/*.csv|json`.

**Not committed:** `O1_data.xz` (~49 GB), `cortical_v2_prep/artifacts/`, `nn_model/runs/`, checkpoints. Rebuild steps are in `docs/GETTING_STARTED.md`.

**Tests:** `cd nn_model && ./run_tests.sh` (uv workspace) — expect 106 passed, 22 skipped, 3 deselected. Optional ledger/Elman tests skip without local `runs/benchmark/refs.json`.

## Local environment (uv)

The repository is a [uv](https://docs.astral.sh/uv/) workspace with one shared `.venv` and one `uv.lock` (Python 3.11). This is the recommended local workflow on macOS; the conda `environment.yml` files remain for Linux/CUDA reproducibility.

```bash
uv sync --all-packages  # install all three components + dev tooling
uv run pre-commit install
uv run cortical-v2-prep --help

make lint               # ruff
make format             # apply Ruff fixes, organize imports, and format
make format-check       # check Ruff fixes/imports and formatting
make type               # mypy (typed core: cortical_v2_prep/src, nn_model/src)
make test               # pytest for all three components
make check              # lint + type + test
```

Torch installs from PyPI (MPS on Apple Silicon). On Linux/CUDA hosts, `pyproject.toml` automatically selects the `pytorch-cu126` index (`torch 2.14.1+cu126`, compatible with Driver 580 / CUDA 13.0 and RTX 4080/5000 Ada nodes). For parallel multi-GPU execution on a Slurm cluster, see [`docs/SLURM_CLUSTER_GUIDE.md`](docs/SLURM_CLUSTER_GUIDE.md).

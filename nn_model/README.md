# `nn_model` — Part I population-graph RNN (scaffold)

PyTorch-focused package for models driven by the production biological blueprint. Extraction outputs live under **`brain_data_extraction/data/generated/`** (gitignored); this package only **reads** them via `nn_model.config.default_blueprint_path()`.

## Do not mix environments

| Environment | Purpose |
|-------------|---------|
| **`parti_nn`** | **This** package: PyTorch, pytest, pandas, training/smoke tests. Create from [`environment.yml`](environment.yml) or [`requirements-cpu.txt`](requirements-cpu.txt). |
| **`bbp_env`** | Blue Brain / SONATA extraction only. **Do not** run `nn_model` tests or training with `bbp_env` or `.../bbp_env/bin/python` — it avoids breaking Blue Brain pins and keeps AI deps out of extraction. |

`pytest` is declared in **`environment.yml`** and **`requirements-cpu.txt`** and in **`pyproject.toml`** dependencies so it is part of the env definition, not something to `pip install` ad hoc before each run.

## Layout

- `src/nn_model/` — importable package (`config`, `blueprint`, `topology`, `rnn` stub).
- `tests/` — smoke tests (skip if blueprint CSV absent).
- `run_tests.sh` — runs pytest with `PYTHONPATH=src`; **exits with an error if `bbp_env` is active**.

## One-time setup (`parti_nn`)

### Option A — CUDA (GPU)

```bash
cd PartI/nn_model
conda env create -f environment.yml    # creates env name: parti_nn (includes pytorch, pytest, …)
conda activate parti_nn
pip install -e . --no-deps               # register package; torch already from conda
# Optional: pip install -e ".[torch]"    # only if you skipped conda torch and need pip torch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Adjust `pytorch-cuda=12.4` in `environment.yml` if your NVIDIA driver needs another CUDA major ([pytorch.org](https://pytorch.org)).

### Option B — CPU only

```bash
conda create -n parti_nn python=3.11 pip
conda activate parti_nn
pip install -r requirements-cpu.txt      # torch (CPU) + numpy + pandas + pytest (pinned file)
pip install -e . --no-deps               # or: pip install -e .  (pulls numpy/pandas/pytest again; harmless)
```

## Tests (always under `parti_nn`)

```bash
conda activate parti_nn
cd PartI/nn_model
./run_tests.sh
# same as:  PYTHONPATH=src pytest tests -q
```

If the prod-run CSV is missing, blueprint tests **skip** (so CI without data still passes).

## Blueprint path

Default file: `brain_data_extraction/data/generated/prod-run/biological_blueprint.csv` (relative to Part I repo root).

Override:

```bash
export PARTI_BLUEPRINT_CSV=/path/to/biological_blueprint.csv
```

## Topology note

See [`../brain_data_extraction/docs/nn_topology.md`](../brain_data_extraction/docs/nn_topology.md) for tensor layout, Dale signs, and I/O bins.

# Part I — brain-inspired NN (monorepo layout)

Three code trees plus shared small prod-run tables. **Start here:** [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

| Tree | Purpose | Environment |
|------|---------|-------------|
| [`brain_data_extraction/`](brain_data_extraction/) | SONATA / BluePySnap extraction → blueprint CSVs | `brain_extract` ([`environment.yml`](brain_data_extraction/environment.yml)) |
| [`cortical_v2_prep/`](cortical_v2_prep/) | V2 topology + p-MNIST caches (`artifacts/`, gitignored) | `parti_nn` + `pip install -e .` |
| [`nn_model/`](nn_model/) | V2 cortical GRU, challenges, engineering baseline | `parti_nn` ([`environment.yml`](nn_model/environment.yml)) |

Do **not** install PyTorch into `brain_extract`, and do **not** run `nn_model` training inside `brain_extract`.

**Committed:** source code, tests, docs, notebooks, small `brain_data_extraction/data/generated/prod-run/*.csv|json`.

**Not committed:** `O1_data.xz` (~49 GB), `cortical_v2_prep/artifacts/`, `nn_model/runs/`, `best_model.pt`. Rebuild steps are in `docs/GETTING_STARTED.md`.

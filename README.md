# Part I — brain-inspired NN (monorepo layout)

Three code trees plus shared prod-run tables. **Start here:** [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) · **Navigation:** [`docs/READER_MAP.md`](docs/READER_MAP.md).

| Tree | Purpose | Environment |
|------|---------|-------------|
| [`brain_data_extraction/`](brain_data_extraction/) | SONATA extraction → blueprint CSVs | `brain_extract` |
| [`cortical_v2_prep/`](cortical_v2_prep/) | Topology + p-MNIST caches (`artifacts/`, gitignored) | `parti_nn` |
| [`nn_model/`](nn_model/) | GRU-bio / RNN-bio, artificial baselines, fair benchmark | `parti_nn` |

Do **not** install PyTorch into `brain_extract`, and do **not** run `nn_model` training inside `brain_extract`.

**Committed:** source, tests, docs, notebooks, `brain_data_extraction/data/generated/prod-run/*.csv|json`.

**Not committed:** `O1_data.xz`, `cortical_v2_prep/artifacts/`, `nn_model/runs/`, checkpoints. Rebuild steps are in `docs/GETTING_STARTED.md`.

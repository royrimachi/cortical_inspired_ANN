# Part I — brain-inspired NN (monorepo layout)

Three code trees plus shared prod-run tables. **Start here:** [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) · **Navigation:** [`docs/READER_MAP.md`](docs/READER_MAP.md).

| Tree | Purpose | Environment |
|------|---------|-------------|
| [`brain_data_extraction/`](brain_data_extraction/) | SONATA / BluePySnap extraction → blueprint CSVs | `brain_extract` ([`environment.yml`](brain_data_extraction/environment.yml)) |
| [`cortical_v2_prep/`](cortical_v2_prep/) | Topology + p-MNIST caches (`artifacts/`, gitignored) | `parti_nn` + `pip install -e .` |
| [`nn_model/`](nn_model/) | GRU-bio / RNN-bio, artificial baselines, fair benchmark | `parti_nn` ([`environment.yml`](nn_model/environment.yml)) |

Do **not** install PyTorch into `brain_extract`, and do **not** run `nn_model` training inside `brain_extract`.

**Committed:** source, tests, docs, notebooks, `brain_data_extraction/data/generated/prod-run/*.csv|json`.

**Not committed:** `O1_data.xz` (~49 GB), `cortical_v2_prep/artifacts/`, `nn_model/runs/`, checkpoints. Rebuild steps are in `docs/GETTING_STARTED.md`.

**Tests:** `cd nn_model && ./run_tests.sh` (in `parti_nn`) — expect 110 passed; 7 ledger/elman tests fail without local `runs/benchmark/refs.json` (optional legacy benchmark).

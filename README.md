# Part I — brain-inspired NN (monorepo layout)

This repository is split into two **isolated concerns** and two **conda environments**:

| Tree | Purpose | Conda env |
|------|---------|-----------|
| [`brain_data_extraction/`](brain_data_extraction/) | SONATA / BluePySnap edge streaming, pathway CSVs, blueprint plots | `brain_extract` ([`environment.yml`](brain_data_extraction/environment.yml)) |
| [`nn_model/`](nn_model/) | PyTorch population-graph RNN scaffold and tests | `parti_nn` ([`nn_model/environment.yml`](nn_model/environment.yml)) |

Do **not** install PyTorch into `brain_extract`, and do **not** run `nn_model` tests inside `bbp_env` / `brain_extract` interchangeably with the ANN stack — see each package’s `README.md`.

Large assets and generated tables live under `brain_data_extraction/data/` (`generated/` is gitignored).

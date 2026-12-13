# Reader map — Part I pipeline

One-page index for reproducing the thesis **extraction → cortical prep → biological models → fair benchmark** line.

## Pipeline

1. **[`brain_data_extraction/`](../brain_data_extraction/)** — SONATA extraction → blueprint CSVs (`data/generated/prod-run/`).
2. **[`cortical_v2_prep/`](../cortical_v2_prep/)** — topology + `w_bio_blocks.pt` + p-MNIST caches (`artifacts/`, gitignored).
3. **[`nn_model/`](../nn_model/)** — train/eval:
   - **`nn_model_biological`** — GRU-bio (`gru_bio`) and RNN-bio (`rnn_bio`)
   - **`nn_model_artificial`** — dense GRU/RNN baselines (parameter-matched)
   - **`nn_model.benchmark`** — fair comparison protocol

## Quick commands

```bash
# Env (both prep and nn_model)
conda activate parti_nn
cd PartI/nn_model && pip install -e . --no-deps
cd ../cortical_v2_prep && pip install -e .

# Tests (106 pass, 22 skip, 3 deselected with -m "not slow";
# optional ledger tests skip without runs/benchmark/refs.json)
cd PartI/nn_model && ./run_tests.sh

# Train thesis suite (scan first)
cd PartI/nn_model
bash scripts/run_thesis_suite.sh
python scripts/run_thesis_suite.py --scan-only
```

## Docs

| Topic | Location |
|-------|----------|
| End-to-end setup | [`GETTING_STARTED.md`](GETTING_STARTED.md) |
| Biological training | [`../nn_model/docs/biological_experiments.md`](../nn_model/docs/biological_experiments.md) |
| RNN-bio design | [`../nn_model/docs/rnn_bio_design.md`](../nn_model/docs/rnn_bio_design.md) |
| Bio vs artificial benchmark | [`../nn_model/docs/bio_art_benchmark.md`](../nn_model/docs/bio_art_benchmark.md) |
| Methodology index | [`../nn_model/docs/biological_methodology_index.md`](../nn_model/docs/biological_methodology_index.md) |

## Package layout (`nn_model/src/`)

- `nn_model_biological/` — cortical p-MNIST models (`gru_bio/`, `rnn_bio/`, `common/`)
- `nn_model_artificial/` — engineering baselines (no biological imports)
- `nn_model/benchmark/` — suites, ledger, reports
- `nn_model/tau_config.py`, `nn_model/topology.py` — shared helpers

Legacy V1 whisker / block-sparse challenge code has been removed from the public tree.

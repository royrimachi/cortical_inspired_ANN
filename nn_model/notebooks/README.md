# Notebooks (`nn_model/notebooks`)

Reader map for reproducing and validating thesis numbers. Run from `nn_model/` with `parti_nn` and `PYTHONPATH=src` (set in each notebook).

| Notebook | Purpose |
|----------|---------|
| [`00_getting_started.ipynb`](00_getting_started.ipynb) | Environment and cache preflight, smoke train |
| [`01_param_ledger_derivation.ipynb`](01_param_ledger_derivation.ipynb) | Step-by-step **A / B** ledger for gated GRU and cortical Elman; asserts thesis counts |
| [`02_param_ledger_matching.ipynb`](02_param_ledger_matching.ipynb) | Before benchmark training: solve matched **H** for engineering GRU/RNN (A-match / B-match) |
| [`03_run_dashboard.ipynb`](03_run_dashboard.ipynb) | Training curves, weight panels, gate biases, run inspection |
| [`04_pmnist_eval.ipynb`](04_pmnist_eval.ipynb) | Test-set evaluation on a checkpoint |
| [`05_bio_vs_artificial.ipynb`](05_bio_vs_artificial.ipynb) | Load benchmark suite outputs and comparison reports |
| [`06_stress_test_analysis.ipynb`](06_stress_test_analysis.ipynb) | Stress tests (`eval_stress.json`) |
| [`07_thesis_results_audit.ipynb`](07_thesis_results_audit.ipynb) | Scan `runs/` for `best_meta.json` / `grid_summary.csv`; tables for thesis (tolerates incomplete runs) |

**Related docs:** [`docs/bio_art_benchmark.md`](../docs/bio_art_benchmark.md), [`docs/rnn_bio_design.md`](../docs/rnn_bio_design.md).

# Notebooks (`nn_model/notebooks`)

Reader map for reproducing and validating thesis numbers. Run from `nn_model/` with `parti_nn` and `PYTHONPATH=src` (set in each notebook).

| Notebook | Purpose |
|----------|---------|
| [`param_ledger_derivation.ipynb`](param_ledger_derivation.ipynb) | Step-by-step **A / B** ledger for gated GRU and cortical Elman; asserts thesis §9.1.1 counts |
| [`bio_art_param_ledger.ipynb`](bio_art_param_ledger.ipynb) | Before benchmark training: solve matched **H** for engineering GRU/RNN (A-match / B-match) |
| [`thesis_results_audit.ipynb`](thesis_results_audit.ipynb) | Scan `runs/` for `best_meta.json` / `grid_summary.csv`; tables for thesis (tolerates incomplete runs) |
| [`v2_run_dashboard.ipynb`](v2_run_dashboard.ipynb) | Training curves, weight panels, run inspection |
| [`v2_pmnist_eval.ipynb`](v2_pmnist_eval.ipynb) | Test-set evaluation on a checkpoint |
| [`v2_vs_artificial_comparison.ipynb`](v2_vs_artificial_comparison.ipynb) | Load benchmark suite outputs and comparison reports |
| [`bio_art_benchmark_analysis.ipynb`](bio_art_benchmark_analysis.ipynb) | Stress tests (`eval_stress.json`) |
| [`00_getting_started_v2.ipynb`](00_getting_started_v2.ipynb) | Environment and cache preflight |

**Related docs:** [`docs/bio_art_benchmark.md`](../docs/bio_art_benchmark.md), [`docs/rnn_bio_design.md`](../docs/rnn_bio_design.md).

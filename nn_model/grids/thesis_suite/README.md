# Thesis suite (45 runs) — filesystem-discovered grid

**Single entry point for all H512 thesis training.** Runs are discovered from [`runs/biological/`](../../runs/biological/) and [`runs/artificial/`](../../runs/artificial/) only. Do not use [`runs/FINAL_H512_RUNBOOK.md`](../../runs/FINAL_H512_RUNBOOK.md) or legacy grid manifests.

## Regenerate manifest

```bash
# From PartI/nn_model:
python grids/thesis_suite/build_thesis_manifest.py
python scripts/discover_runs.py          # human-readable list
python scripts/discover_runs.py --json   # full rows
```

The manifest has **45** rows across six groups: `final` (22), `fashion` (8), `trainaug` (8), `random_conn` (4), `elman_pc` (1), and `variants` (2 GRU ablations). Rows come from on-disk folders under `runs/biological/` and `runs/artificial/`, plus synthesized rows when folders are missing (e.g.\ GRU `random_conn` pair, cortical Elman PC baseline).

## Cortical Elman PC-only (`elman_pc`)

```
runs/biological/rnn/H512/p28/baseline/rnn_bio_H512_p28_fixedk_pure_builtin_baseline/
```

`cell_type=rnn_bio`, `recurrence_mode=pc` (PC columns of $W_{\mathrm{eff}}$ only). Distinct from `rnnfull/` full-mask Elman runs.

## Bio random_conn layout (GRU mirrors RNN)

Both heterogeneous and `const_tau` live under `H512/p28/random_conn_baseline/`:

```
runs/biological/gru/H512/p28/random_conn_baseline/gru_bio_H512_p28_random_conn_builtin_baseline/
runs/biological/gru/H512/p28/random_conn_baseline/gru_bio_H512_p28_random_conn_builtin_baseline_const_tau/
runs/biological/rnnfull/H512/p28/random_conn_baseline/rnn_bio_full_H512_p28_random_conn_builtin_baseline/
runs/biological/rnnfull/H512/p28/random_conn_baseline/rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau/
```

**Safe delete:** never use shell globs on run names (`rm ...gru_bio_*`). Delete only the full exact directory path.

## Train

```bash
bash scripts/run_thesis_suite.sh              # interactive (asks background y/N)
python scripts/run_thesis_suite.py --scan-only

# Restore GRU random_conn pair (after removing any wrong-path folder):
python scripts/run_thesis_suite.py \
  --only gru_bio_H512_p28_random_conn_builtin_baseline,gru_bio_H512_p28_random_conn_builtin_baseline_const_tau \
  --train --background

python scripts/run_thesis_suite.py --group random_conn --train -b
python scripts/run_thesis_suite.py --all --train --background
```

Monitor background job:

```bash
tail -f runs/grids/thesis_suite/train.log
cat runs/grids/thesis_suite/grid_summary.csv
python scripts/audit_thesis_runs.py
```

`--skip-complete` uses audit trust (only **complete + trusted** runs are skipped).

## After training finishes

```bash
cd ~/TFG/PartI/nn_model
ps aux | grep -E 'train_grid_manifest|run_thesis_suite' | grep -v grep
tail -f runs/grids/thesis_suite/train.log

python grids/thesis_suite/build_thesis_manifest.py
python scripts/audit_thesis_runs.py
python scripts/compare_random_conn_ablation.py
PYTHONPATH=src python scripts/export_results_synthesis_tables.py
```

Expect audit **45/45** complete with GRU `const_tau` under `random_conn_baseline/`.

## Audit / compare

```bash
python scripts/audit_thesis_runs.py
python scripts/compare_random_conn_ablation.py
PYTHONPATH=src python scripts/export_results_synthesis_tables.py
```

[`hyperparams.json`](hyperparams.json) remains as a fallback source for missing or archived runs; discovery uses it before synthesizing placeholder rows for special runs (random-connectivity `const_tau`, Elman PC, and variants).

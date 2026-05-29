# Training grids (versioned)

Grid **specifications** live here so machines stay in sync via git. Training **outputs** (checkpoints, `metrics.csv`, grid logs) go under [`runs/`](../runs/) (gitignored).

## Final H512 suite (primary)

| Path | Purpose |
|------|---------|
| [`final_h512/master_manifest.json`](final_h512/master_manifest.json) | **22 runs** — p28 (7 bio axes) + p14 baseline; BIO + ART B-match |
| [`final_h512/build_master_manifest.py`](final_h512/build_master_manifest.py) | Regenerate manifest from `final_h512_run_manifest.json` |
| [`final_h512_run_manifest.json`](final_h512_run_manifest.json) | Source matrix (all phases; builder filters to final scope) |

**Launch:**

```bash
cd PartI/nn_model
bash scripts/run_final_h512_suite.sh          # interactive: preflight → scan → train
python scripts/train_grid_manifest.py         # batch from master_manifest.json
```

Grid logs: `runs/grids/final_h512/suite_grid/`

## Legacy splits (historical)

PC-split manifests under `lr_axis_split/`, `h512_p28_*_split/`, `p14_baseline_split/`, and scattered `final_h512_art_pc*_*.json` are **deprecated** for new training. Use `final_h512/master_manifest.json` and filter with `--only` or the interactive suite.

| Legacy script | Replacement |
|---------------|-------------|
| `train_grid_h512_gru_remaining_axes.py` | `train_grid_manifest.py` |
| `train_grid_final_h512_art.py` | `train_grid_manifest.py` |
| `launch_p14_*`, `launch_final_h512_art_*`, `launch_gru_remaining_axes_*` | `run_final_h512_suite.sh` |

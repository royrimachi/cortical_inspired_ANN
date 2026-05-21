# Training runs (not committed)

Checkpoints and logs under this directory are **gitignored** (~300 MB+ locally). Reproduce via scripts in [`../docs/v2_experiments.md`](../docs/v2_experiments.md).

## Regenerate

```bash
conda activate parti_nn
cd PartI/nn_model
PYTHONPATH=src python scripts/train_grid_v2_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_night \
  --pixels-per-step 28 --device cuda --epochs 100
```

## Per-run artifacts

| File | Content |
|------|---------|
| `config.json` | Hyperparameters, `tau_ms`, `stop_reason`, `best_val_acc` |
| `metrics.csv` | Per-epoch train/val metrics |
| `best_model.pt` | Best validation checkpoint (~13 MB) |

For thesis tables without weights, `metrics.csv` + `config.json` are sufficient.

Optional: publish `best_model.pt` archives as a **GitHub Release** asset, not in the main branch.

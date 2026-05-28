# Training runs (not committed)

Checkpoints and logs under this directory are **gitignored** (~300 MB+ locally). Reproduce via scripts in [`../docs/v2_experiments.md`](../docs/v2_experiments.md).

**Grid manifests** (PC1/PC2 splits, launch docs) are versioned under [`../grids/`](../grids/) — use `git pull` on PC2 instead of copying JSON into `runs/`.

## Regenerate

```bash
conda activate parti_nn
cd PartI/nn_model
PYTHONPATH=src python scripts/train_grid_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_night \
  --pixels-per-step 28 --device cuda --epochs 100
```

## Per-run artifacts

| File | Content |
|------|---------|
| `config.json` | Hyperparameters, `seed`, `tau_ms`, `stop_reason`, `best_val_acc` |
| `metrics.csv` | Per-epoch train/val metrics |
| `best_model.pt` | Best validation checkpoint (~13 MB) |
| `last_model.pt` | Latest epoch weights |
| `checkpoints/epoch_XXXX.pt` | Single pruned full checkpoint (model + optimizer), every 50 epochs by default |

Resume: see [biological_experiments.md](../docs/biological_experiments.md#resume-training) (`python -m nn_model_biological.train --resume-run-dir ...`).

For thesis tables without weights, `metrics.csv` + `config.json` are sufficient.

Optional: publish `best_model.pt` archives as a **GitHub Release** asset, not in the main branch.

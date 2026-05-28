# Training grids (versioned)

Grid **specifications** live here so PC1/PC2 stay in sync via git. Training **outputs** (checkpoints, `metrics.csv`, grid logs) still go under [`runs/`](../runs/) (gitignored).

| Path | Purpose |
|------|---------|
| [`final_h512_run_manifest.json`](final_h512_run_manifest.json) | Master H512 BIO/ART matrix (source for `build_manifests.py`) |
| [`lr_axis_split/`](lr_axis_split/) | LR-axis PC1/PC2 manifests |
| [`h512_p28_remaining_axes_split/`](h512_p28_remaining_axes_split/) | **rnn_bio_full** tau / lambda / output / pool (`checkpoint_every=25`) |
| [`h512_p28_gru_remaining_axes_split/`](h512_p28_gru_remaining_axes_split/) | **gru_bio** same axes, 2+2 PC1/PC2 split (`checkpoint_every=25`) |

## Launchers

| Script | Manifest |
|--------|----------|
| `scripts/train_grid_h512_lr_axis_pc1.py` | `grids/lr_axis_split/pc1_manifest.json` |
| `scripts/train_grid_h512_lr_axis_pc2.py` | `grids/lr_axis_split/pc2_manifest.json` |
| `scripts/train_grid_h512_remaining_axes_pc1.py` | `grids/h512_p28_remaining_axes_split/pc1_manifest.json` (legacy: all gru; prefer gru split) |
| `scripts/train_grid_h512_remaining_axes_pc2.py` | `grids/h512_p28_remaining_axes_split/pc2_manifest.json` |
| `scripts/train_grid_h512_gru_remaining_axes.py` | `grids/h512_p28_gru_remaining_axes_split/pc{1,2}_manifest.json` |
| `scripts/launch_gru_remaining_axes_pc1.sh` | PC1: lambda_half + pool_mean_tail |
| `scripts/launch_gru_remaining_axes_pc2.sh` | PC2: tau_extracted + output_pc_minus_l4 |

Grid logs: `runs/grids/<split_name>/pc{1,2}_grid/` (created automatically).

## PC2 workflow

```bash
git pull   # gets grids/, scripts/, src/
cd nn_model
export PYTHONPATH=src
python grids/h512_p28_remaining_axes_split/build_manifests.py   # optional regen
nohup python scripts/train_grid_h512_remaining_axes_pc2.py ...
```

No manual copy of manifests into `runs/` required.

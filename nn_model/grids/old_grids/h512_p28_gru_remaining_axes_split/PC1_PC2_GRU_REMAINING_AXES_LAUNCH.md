# PC1/PC2 GRU Remaining-Axes Launch (H512 p=28, 2+2 split)

Grid specs are **versioned** under `grids/h512_p28_gru_remaining_axes_split/` (commit + `git pull` on PC2). Training outputs go to `runs/` (gitignored).

This stage runs the four remaining **gru_bio** one-factor axes (excluding baseline and LR), split across two machines per [FINAL_H512_RUNBOOK.md](../../runs/FINAL_H512_RUNBOOK.md).

| axis_change | PC |
|---|---|
| `lambda_half` | PC1 |
| `pool_mean_tail` | PC1 |
| `tau_extracted` | PC2 |
| `output_pc_minus_l4` | PC2 |

Checkpoints: **`checkpoint_every=25`**.

**Do not** launch the old `h512_p28_remaining_axes_split` PC1 grid (all 4 gru on one machine). Use this split instead. **rnn_bio_full** remaining axes stay on `grids/h512_p28_remaining_axes_split/pc2_manifest.json`.

Regenerate manifests after editing the master matrix:

```bash
$PY grids/h512_p28_gru_remaining_axes_split/build_manifests.py
```

## PC1

```bash
cd /home/tfg/TFG/PartI/nn_model   # or your nn_model checkout
export PY="${PY:-$HOME/miniconda3/envs/parti_nn/bin/python}"
bash scripts/launch_gru_remaining_axes_pc1.sh
```

Preflight (manual):

```bash
export PYTHONPATH="$PWD/src"
$PY grids/h512_p28_gru_remaining_axes_split/build_manifests.py
$PY -c "import json; p='grids/h512_p28_gru_remaining_axes_split/pc1_manifest.json'; j=json.load(open(p)); print('pc1_runs=',len(j['runs']))"
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
```

Wait until LR-axis repair is finished before launching (launcher checks `pc1_repair` PID).

## PC2

```bash
cd ~/cortical_inspired_ANN/nn_model
git pull
export PY="${PY:-$HOME/miniconda3/envs/parti_nn/bin/python}"
bash scripts/launch_gru_remaining_axes_pc2.sh
```

Preflight:

```bash
export PYTHONPATH="$PWD/src"
$PY grids/h512_p28_gru_remaining_axes_split/build_manifests.py
$PY -c "import json; p='grids/h512_p28_gru_remaining_axes_split/pc2_manifest.json'; j=json.load(open(p)); print('pc2_runs=',len(j['runs']))"
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
test -f ../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json
```

## Output layout

```
runs/biological/gru/H512_p28_fixedk_pure_lambda_axis/<run_id>/
runs/biological/gru/H512_p28_fixedk_pure_pool_axis/<run_id>/
runs/biological/gru/H512_p28_fixedk_pure_tau_axis/<run_id>/
runs/biological/gru/H512_p28_fixedk_pure_output_axis/<run_id>/
```

## Monitoring

PC1:

```bash
tail -f runs/grids/h512_p28_gru_remaining_axes_split/pc1_grid/launch.log
tail -f runs/grids/h512_p28_gru_remaining_axes_split/pc1_grid/grid_errors.log
cat runs/grids/h512_p28_gru_remaining_axes_split/pc1_grid/grid_summary.csv
```

PC2:

```bash
tail -f runs/grids/h512_p28_gru_remaining_axes_split/pc2_grid/launch.log
tail -f runs/grids/h512_p28_gru_remaining_axes_split/pc2_grid/grid_errors.log
cat runs/grids/h512_p28_gru_remaining_axes_split/pc2_grid/grid_summary.csv
```

## Safety

- Nothing auto-starts except via explicit `launch_gru_remaining_axes_pc*.sh`.
- PC1 launcher refuses to start while `lr_axis_split/pc1_repair` PID is alive.
- LR-axis runs are excluded from these manifests.
- Trainer supports `--skip-complete` to skip runs that already have `best_model.pt`.

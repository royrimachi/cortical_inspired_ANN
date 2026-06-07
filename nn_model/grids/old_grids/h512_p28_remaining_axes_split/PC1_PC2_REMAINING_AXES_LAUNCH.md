# PC1/PC2 Remaining-Axes Launch (H512 p=28)

> **gru_bio:** use [`h512_p28_gru_remaining_axes_split/`](../h512_p28_gru_remaining_axes_split/PC1_PC2_GRU_REMAINING_AXES_LAUNCH.md) (2+2 PC split). **Do not** launch this folder’s PC1 manifest for gru.
>
> **rnn_bio_full:** this folder’s PC2 manifest (4 runs on PC2).

Grid specs are **versioned** under `grids/h512_p28_remaining_axes_split/` (commit + `git pull` on PC2). Training outputs go to `runs/` (gitignored).

This stage runs the four remaining one-factor BIO axes (excluding baseline and LR), with all other settings frozen per [FINAL_H512_RUNBOOK.md](../../runs/FINAL_H512_RUNBOOK.md).

Axes included:
- `tau_extracted` (extracted membrane taus)
- `lambda_half` (lambda_r/z/h = 0.5)
- `output_pc_minus_l4` (readout bins `L23_PC`, `L5_PC`, `L6_PC`)
- `pool_mean_tail` (readout_pool = mean_tail)

Run split:
- **PC1 (4 runs):** `gru_bio` only
- **PC2 (4 runs):** `rnn_bio_full` only

Checkpoints: **`checkpoint_every=25`**.

Regenerate manifests after editing the master matrix:

```bash
$PY grids/h512_p28_remaining_axes_split/build_manifests.py
```

## PC1 (this machine)

```bash
REPO_ROOT="/home/tfg/TFG/PartI/nn_model"
PY="/home/tfg/miniconda3/envs/parti_nn/bin/python"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"
```

Preflight:

```bash
$PY grids/h512_p28_remaining_axes_split/build_manifests.py
$PY -c "import json; p='grids/h512_p28_remaining_axes_split/pc1_manifest.json'; j=json.load(open(p)); print('pc1_runs=',len(j['runs']),'ckpt=',j['checkpoint_every'])"
test -f /home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
test -f /home/tfg/TFG/PartI/brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json
```

Launch:

```bash
nohup $PY scripts/train_grid_h512_remaining_axes_pc1.py \
  > runs/grids/h512_p28_remaining_axes_split/pc1_grid/launch.log 2>&1 &
echo $! > runs/grids/h512_p28_remaining_axes_split/pc1_grid/launch.pid
```

## PC2

```bash
REPO_ROOT="/home/andreu-cuina/cortical_inspired_ANN/nn_model"
PY="/home/andreu-cuina/miniconda3/envs/parti_nn/bin/python"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"
git pull   # manifests + scripts
```

Preflight (sync prep cache on PC2 if needed):

```bash
$PY grids/h512_p28_remaining_axes_split/build_manifests.py
$PY -c "import json; p='grids/h512_p28_remaining_axes_split/pc2_manifest.json'; j=json.load(open(p)); print('pc2_runs=',len(j['runs']),'ckpt=',j['checkpoint_every'])"
test -f /home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
```

Launch:

```bash
nohup $PY scripts/train_grid_h512_remaining_axes_pc2.py \
  > runs/grids/h512_p28_remaining_axes_split/pc2_grid/launch.log 2>&1 &
echo $! > runs/grids/h512_p28_remaining_axes_split/pc2_grid/launch.pid
```

## Output layout

```
runs/biological/gru/H512_p28_fixedk_pure_{tau,lambda,output,pool}_axis/<run_id>/
runs/biological/rnnfull/H512_p28_fixedk_pure_{tau,lambda,output,pool}_axis/<run_id>/
```

## Monitoring

PC1:

```bash
tail -f runs/grids/h512_p28_remaining_axes_split/pc1_grid/launch.log
tail -f runs/grids/h512_p28_remaining_axes_split/pc1_grid/grid_errors.log
cat runs/grids/h512_p28_remaining_axes_split/pc1_grid/grid_summary.csv
```

PC2:

```bash
tail -f runs/grids/h512_p28_remaining_axes_split/pc2_grid/launch.log
tail -f runs/grids/h512_p28_remaining_axes_split/pc2_grid/grid_errors.log
cat runs/grids/h512_p28_remaining_axes_split/pc2_grid/grid_summary.csv
```

## Safety

- Nothing auto-starts; launch is explicit.
- Run one launcher per machine (PC1 and PC2 are disjoint).
- Do not reuse legacy `*_exttau` / `*_defaulttau` folders.
- LR-axis leftovers stay on the LR launcher (`grids/lr_axis_split/`), not this grid.

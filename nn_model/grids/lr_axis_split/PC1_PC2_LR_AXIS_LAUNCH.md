# PC1/PC2 LR-Axis Launch (H512, baseline-fixed)

Grid specs are **versioned** under `grids/lr_axis_split/` (`git pull` on PC2). Training outputs go to `runs/` (gitignored).

This stage runs only the LR axis with all non-LR settings frozen:
- H512, p=28, builtin tau
- lambda_r=lambda_z=lambda_h=1.0
- readout_pool=last
- readout_bins=(L6_PC,L5_PC)
- input_bins=(L4_PC,L6_PC)

Run split:
- PC1 (4 runs): `gru_bio` baseline/lr_down/lr_up + `rnn_bio_full` baseline
- PC2 (2 runs): `rnn_bio_full` lr_down/lr_up

Periodic checkpoints: `checkpoint_every=50`.

## PC1 (this machine)

```bash
REPO_ROOT="/home/tfg/TFG/PartI/nn_model"
PY="/home/tfg/miniconda3/envs/parti_nn/bin/python"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"
```

Preflight:

```bash
$PY -c "import json; p='grids/lr_axis_split/pc1_manifest.json'; j=json.load(open(p)); print('pc1_runs=',len(j['runs']))"
```

Launch:

```bash
nohup $PY scripts/train_grid_h512_lr_axis_pc1.py \
  > runs/grids/lr_axis_split/pc1_grid/launch.log 2>&1 &
echo $! > runs/grids/lr_axis_split/pc1_grid/launch.pid
```

## PC2

```bash
REPO_ROOT="/home/andreu-cuina/cortical_inspired_ANN/nn_model"
PY="/home/andreu-cuina/miniconda3/envs/parti_nn/bin/python"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"
git pull
```

Preflight:

```bash
$PY -c "import json; p='grids/lr_axis_split/pc2_manifest.json'; j=json.load(open(p)); print('pc2_runs=',len(j['runs']))"
```

Launch:

```bash
nohup $PY scripts/train_grid_h512_lr_axis_pc2.py \
  > runs/grids/lr_axis_split/pc2_grid/launch.log 2>&1 &
echo $! > runs/grids/lr_axis_split/pc2_grid/launch.pid
```

## Monitoring

PC1:

```bash
tail -f runs/grids/lr_axis_split/pc1_grid/launch.log
cat runs/grids/lr_axis_split/pc1_grid/grid_summary.csv
```

PC2:

```bash
tail -f runs/grids/lr_axis_split/pc2_grid/launch.log
cat runs/grids/lr_axis_split/pc2_grid/grid_summary.csv
```

Restart after interruption is safe; each run writes its own output folder and checkpoints.

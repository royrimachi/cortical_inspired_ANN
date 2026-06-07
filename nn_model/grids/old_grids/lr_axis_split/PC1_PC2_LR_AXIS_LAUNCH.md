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

## PC1 repair (incomplete gru lr_up + missing rnn baseline)

If PC1 crashed before finishing `gru_bio_…_lr_up` (no `best_model.pt`) or never created `rnn_bio_full_…_baseline`, use the **2-run repair** manifest (`checkpoint_every=25`). This does **not** retrain gru baseline/lr_down.

One command:

```bash
bash scripts/launch_lr_axis_pc1_repair.sh
```

Manual equivalent (same as the launcher script):

```bash
rm -rf runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis/gru_bio_H512_p28_fixedk_pure_builtin_lr_up{,_partial_*}
nohup $PY scripts/train_grid_h512_lr_axis_pc1.py \
  --manifest grids/lr_axis_split/pc1_repair_manifest.json \
  --grid-dir runs/grids/lr_axis_split/pc1_repair \
  --only gru_bio_H512_p28_fixedk_pure_builtin_lr_up,rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline \
  > runs/grids/lr_axis_split/pc1_repair/launch.log 2>&1 &
```

Monitor:

```bash
tail -f runs/grids/lr_axis_split/pc1_repair/launch.log
cat runs/grids/lr_axis_split/pc1_repair/grid_summary.csv
```

Success: both output dirs contain `best_model.pt` and `config.json` with `finished_at`; `grid_summary.csv` shows `status=ok` for both rows.

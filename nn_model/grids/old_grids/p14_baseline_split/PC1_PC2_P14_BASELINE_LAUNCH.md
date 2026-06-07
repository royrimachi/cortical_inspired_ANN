# PC1/PC2 — p14 baseline BIO launch

Baseline-only p14 plan:

- **PC1**: `gru_bio_H512_p14_fixedk_pure_builtin_baseline`
- **PC2**: `rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline`

Manifests:

- `grids/p14_baseline_split/pc1_manifest.json`
- `grids/p14_baseline_split/pc2_manifest.json`

## p14 B targets used for ART matching

Computed from p14 biological baseline ledgers (`input_bins=L4_PC,L6_PC`, `readout_bins=L6_PC,L5_PC`):

- `gru_bio` p14 baseline: **B = 8871**
- `rnn_bio_full` p14 baseline: **B = 7847**

## Cache prerequisite

All p14 runs require:

- `../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt`

Launch scripts **check and stop** if missing, with guidance to create cache.

Optional cache builder (run only when approved):

```bash
cd PartI/nn_model
bash scripts/build_pmnist_cache_p14.sh
```

## PC1 launch (gru_bio baseline)

```bash
cd PartI/nn_model
bash scripts/launch_p14_bio_pc1.sh
```

Outputs:

- log: `runs/grids/p14_baseline_split/pc1_grid/launch.log`
- summary: `runs/grids/p14_baseline_split/pc1_grid/grid_summary.csv`

## PC2 launch (rnn_bio_full baseline)

```bash
cd PartI/nn_model
bash scripts/launch_p14_bio_pc2.sh
```

Outputs:

- log: `runs/grids/p14_baseline_split/pc2_grid/launch.log`
- summary: `runs/grids/p14_baseline_split/pc2_grid/grid_summary.csv`

## Monitor

```bash
tail -f runs/grids/p14_baseline_split/pc1_grid/launch.log
tail -f runs/grids/p14_baseline_split/pc2_grid/launch.log
```

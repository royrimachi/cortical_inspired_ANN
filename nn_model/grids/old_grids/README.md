# Legacy grid specifications (archived)

PC-split manifests and launch docs used while bringing up the H512 suite. **Do not use for new training.**

Reproduce thesis results with:

```bash
cd PartI/nn_model
bash scripts/run_thesis_suite.sh
```

## Contents

| Path | Role |
|------|------|
| [`sources/`](sources/) | `final_h512_run_manifest.json` and art PC manifests (inputs to `final_h512/build_master_manifest.py`) |
| [`lr_axis_split/`](lr_axis_split/) | LR axis PC1/PC2 grids |
| [`h512_p28_*_split/`](h512_p28_remaining_axes_split/) | Remaining bio axes splits |
| [`p14_baseline_split/`](p14_baseline_split/) | p14 bio baseline splits |
| [`final_h512_art/`](final_h512_art/) | Art B-match launch notes |
| [`pc2_fashion_p14_random_conn/`](pc2_fashion_p14_random_conn/) | Superseded PC2 fashion + random-conn bundle |

Deprecated trainers: [`../../scripts/old_grids/`](../scripts/old_grids/).

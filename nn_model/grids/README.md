# Training grids

**Canonical:** [`thesis_suite/`](thesis_suite/) — 45 runs, one manifest, one launcher.

```bash
cd PartI/nn_model
bash scripts/run_thesis_suite.sh
python scripts/train_grid_manifest.py   # defaults to thesis_suite manifest
```

## thesis_suite/

| File | Role |
|------|------|
| [`thesis_suite/hyperparams.json`](thesis_suite/hyperparams.json) | Run hyperparameters (no absolute paths) |
| [`thesis_suite/thesis_manifest.json`](thesis_suite/thesis_manifest.json) | Built manifest with portable paths |
| [`thesis_suite/build_thesis_manifest.py`](thesis_suite/build_thesis_manifest.py) | Regenerate manifest |

## Optional subset manifest

[`final_h512/master_manifest.json`](final_h512/master_manifest.json) — 22-run fair-comparison subset, built from the same `hyperparams.json` via [`final_h512/build_master_manifest.py`](final_h512/build_master_manifest.py).

## Archived

[`old_grids/`](old_grids/) — PC-split manifests and historical launch docs.  
[`../scripts/old_grids/`](../scripts/old_grids/) — deprecated `train_grid_*` scripts.

Do **not** use archived grids for new training.

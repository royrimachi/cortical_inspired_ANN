# Training runs layout

Checkpoints and metrics for the **thesis suite** (45 runs; see [`grids/thesis_suite/`](../grids/thesis_suite/)) use a single canonical tree under `runs/biological/` and `runs/artificial/`. Grid launch logs stay under `runs/grids/`.

The **22-run fair-comparison subset** (`grids/final_h512/`, [`FINAL_H512_RUNBOOK.md`](FINAL_H512_RUNBOOK.md)) is a historical subset of the same layout.

## Canonical paths

Leaf directory name = **`run_id`** (stable across machines).

```text
runs/
  biological/{gru|rnnfull}/H512/p{14|28}/{axis}/<run_id>/
  artificial/{gru|rnn}/H512/p{14|28}/{B_int}/<run_id>/
  grids/                    # launch logs only
  old_runs/                 # legacy experiments (post-migration)
  README.md
  FINAL_H512_RUNBOOK.md
```

**Bio axis folders** (p28): `baseline`, `lr_down`, `lr_up`, `lambda_half`, `pool_mean_tail`, `tau_extracted`, `output_pc_minus_l4`.

**Art B folders**: integer `reference_target_B` (e.g. `11951/art_gru_H512_p28_B11951/`).

## Discovery API

Use [`src/nn_model/run_layout.py`](../src/nn_model/run_layout.py):

- `canonical_run_dir(run_id)` / `resolve_run_dir(run_id)`
- `is_complete(run_dir)` — requires `metrics.csv`, `best_meta.json`, and `best_model.pt`

## Training & launch

| Entry | Purpose |
|-------|---------|
| `bash scripts/run_thesis_suite.sh` | Interactive preflight + train thesis suite (45 runs) |
| `python scripts/train_grid_manifest.py` | Batch train from manifest (defaults to `thesis_suite`) |
| `grids/thesis_suite/thesis_manifest.json` | 45-run spec (regen: `python grids/thesis_suite/build_thesis_manifest.py`) |
| `bash scripts/run_final_h512_suite.sh` | Legacy 22-run subset launcher |
| `grids/final_h512/master_manifest.json` | 22-run subset (regen: `python grids/final_h512/build_master_manifest.py`) |

## Migration

One-time local disk layout:

```bash
python scripts/migrate_runs_to_canonical.py          # dry-run
python scripts/migrate_runs_to_canonical.py --apply  # move 22 runs + sweep legacy
```

`runs/` is gitignored; collaborators run migration on their checkout after pulling code.

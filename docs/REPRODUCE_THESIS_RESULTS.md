# Reproducing the thesis results

End-to-end instructions for regenerating the authors' reported results: the
**H512 thesis suite** (45 runs) covering GRU-bio, RNN-bio (PC/full),
parameter-matched artificial GRU/RNN baselines, Fashion-MNIST, train-time
augmentation, random-connectivity ablation, and GRU variants.

> The older commands and docs refer to the repository root as `PartI/`.
> In this checkout the root is the current repository directory.

## What you are reproducing

The committed thesis tables and figures are the reference outputs:

| Artifact | Location |
|----------|----------|
| Results synthesis tables | `nn_model/docs/generated/results_synthesis/tables.tex` |
| H512 progress tables | `nn_model/docs/generated/h512_progress/*.tex` |
| Results synthesis memo | `nn_model/docs/H512_bio_art_results_synthesis.tex` |
| H512 progress report | `nn_model/docs/h512_progress_report.tex` |
| Training runs (gitignored) | `nn_model/runs/` |

The canonical launcher is `nn_model/scripts/run_thesis_suite.py`. The exact
hyperparameters and seeds are pinned in
`nn_model/grids/thesis_suite/thesis_manifest.json` (`seed: 0`, 200 epochs,
early stopping, `allow_hparam_override: false`).

## 1. Environment

The repository is a `uv` workspace targeting Python 3.11.

```bash
cd /Users/royrimachi/Projects/upc/tfm/cortical_inspired_ANN

uv sync --all-packages
uv run pre-commit install      # optional
```

All commands below run inside the workspace environment created by `uv sync`;
there is no conda step. Prefix Python entry points with `uv run`, or activate
the environment explicitly with `source .venv/bin/activate` if you prefer.

For an exact and practical reproduction, use a **Linux + CUDA** host (or the **Slurm multi-GPU pipeline** documented in [`docs/SLURM_CLUSTER_GUIDE.md`](SLURM_CLUSTER_GUIDE.md)). On macOS, `pyproject.toml` uses PyPI wheels with Apple Silicon Metal (`MPS`) support (pass `--device mps` explicitly for local testing; leaving `--device` unset falls back to CPU when `"device": "cuda"` in the manifest). On Linux, `pyproject.toml` automatically selects the `pytorch-cu126` index when running `uv sync --all-packages`.

## 2. Sanity-check the checkout

The biological blueprint is already committed. You do **not** need the
~49 GB `O1_data.xz` or the SONATA extraction step.

```bash
ls brain_data_extraction/data/generated/prod-run/biological_blueprint.csv

cd nn_model
uv run pytest tests -q -m "not slow"
```

Expected: **106 passed, 0 failed, 22 skipped, 3 deselected**. The 7 optional
ledger/Elman tests skip automatically when a local
`runs/benchmark/refs.json` is absent; they do not indicate a broken setup.

`./run_tests.sh` is a thin wrapper around the same command; it detects `uv`
and reuses the workspace environment, so it no longer requires a conda
environment.

## 3. Build the prep artifacts and caches (one time)

These outputs are gitignored under `cortical_v2_prep/artifacts/`, so they
must be rebuilt.

```bash
cd cortical_v2_prep

# 1) Frozen topology / W_bio / within-block masks from the prod-run blueprint
uv run cortical-v2-prep --config configs/h512_within_fixedk_pure.yaml extract

# 2) MNIST p-MNIST caches for p=14 and p=28
uv run cortical-v2-prep --config configs/h512_within_fixedk_pure.yaml \
  build_mnist_cache --pixels-per-step 14 28

# 3) Fashion-MNIST caches using the SAME permutation
uv run cortical-v2-prep --config configs/h512_within_fixedk_pure.yaml \
  build_mnist_cache --dataset fashion_mnist --pixels-per-step 14 28 \
  --reuse-perm artifacts/H512_within_fixedk_pure/perm_784.pt

# 4) Random-matched topology + its p28 cache
uv run cortical-v2-prep build_random_matched \
  --reference artifacts/H512_within_fixedk_pure \
  --output artifacts/H512_within_fixedk_random_matched

uv run cortical-v2-prep \
  --config configs/h512_within_fixedk_random_matched.yaml \
  build_mnist_cache --pixels-per-step 28

# Optional artifact checks
uv run cortical-v2-prep --config configs/h512_within_fixedk_pure.yaml verify
```

Expected under `cortical_v2_prep/artifacts/H512_within_fixedk_pure/`:

- `topology.pt`
- `within_masks.pt`
- `w_bio_blocks.pt`
- `manifest.json`
- `pmnist_cache_p14.pt`
- `pmnist_cache_p28.pt`
- `pfashion_mnist_cache_p14.pt`
- `pfashion_mnist_cache_p28.pt`
- `perm_784.pt`

> The suite launcher can build all of this automatically with
> `--build-artifacts`, but doing it manually once makes failures easier to
> diagnose.

## 4. Smoke-test one canonical run

Before launching all 45 runs, train one biological baseline:

```bash
cd ../nn_model

uv run python scripts/run_thesis_suite.py --scan-only

uv run python scripts/run_thesis_suite.py \
  --only gru_bio_H512_p28_fixedk_pure_builtin_baseline \
  --train --build-artifacts
```

Evaluate the run:

```bash
uv run python scripts/eval_bio_pmnist.py \
  --run-dir runs/biological/gru/H512/p28/baseline/gru_bio_H512_p28_fixedk_pure_builtin_baseline \
  --batch-size 128
```

## 5. Train the full thesis suite

Use the committed manifest as-is. Do **not** regenerate
`thesis_manifest.json` before training; it pins the published settings.

```bash
cd nn_model

uv run python scripts/run_thesis_suite.py \
  --all --train --build-artifacts --background
```

Monitor progress:

```bash
tail -f runs/grids/thesis_suite/train.log
cat runs/grids/thesis_suite/grid_summary.csv
cat runs/grids/thesis_suite/grid_errors.log
```

If a job is interrupted, resume the missing runs only:

```bash
uv run python scripts/run_thesis_suite.py --group final --train --background

# Or select exact run IDs
uv run python scripts/run_thesis_suite.py \
  --only run_a,run_b --train --background
```

## 6. Audit and regenerate the thesis artifacts

```bash
cd nn_model

uv run python scripts/audit_thesis_runs.py          # expect 45/45 complete
uv run python scripts/compare_random_conn_ablation.py
uv run python scripts/export_results_synthesis_tables.py
uv run python scripts/render_h512_progress_report.py

# Optional full figure bundle (also writes into a sibling memoria/ directory)
uv run python scripts/export_thesis_suite_figures.py
```

Compile the documents:

```bash
cd docs
pdflatex H512_bio_art_results_synthesis.tex
pdflatex h512_progress_report.tex
```

For interactive inspection while training:

```bash
uv run jupyter lab notebooks/07_thesis_results_audit.ipynb
```

## Important notes

- **Exact protocol vs bit-identical numbers.** Seeds and hyperparameters are
  fixed, but CUDA kernels and early stopping can introduce small run-to-run
  differences. Expect to match the reported values closely, not necessarily
  bit-for-bit, especially on different hardware.
- **Reported accuracies are validation accuracy** from `best_meta.json`
  (`best_val_acc`), not test accuracy. `eval_bio_pmnist.py` reports held-out
  test accuracy separately.
- **`runs/` and `cortical_v2_prep/artifacts/` are gitignored**, which is why
  a fresh clone has no results.
- **Fashion caches require `--reuse-perm`** pointing at the canonical MNIST
  `perm_784.pt`; the suite preflight handles this automatically.
- **Do not mix environments.** Run everything in the `uv` workspace
  environment (`.venv`). Do not run training in the legacy
  `brain_extract`/BluePySnap conda environment or any other Python
  environment.
- **Older V2 results.** If you intended the earlier V2 p-MNIST Runs A–D
  (`p=16`/`p=28`, `train_grid_thesis.py`, 10 epochs) rather than the H512
  45-run suite, see `docs/GETTING_STARTED.md` and
  `nn_model/docs/biological_experiments.md`. Those are a different result set
  from the committed thesis tables.

# cortical_v2_prep — V2 pre-model phase

Deterministic extraction of frozen biological topology (`M`, pre-signed `W_bio`, proportional bin widths) and p-MNIST sequence caches for the Cortically-Gated Residual GRU ([`v3_NN_with_GRU.md`](../../v3_NN_with_GRU.md)).

**Does not** train models or modify V1 [`nn_model`](../nn_model/).

## Setup

```bash
cd PartI/cortical_v2_prep
pip install -e .
```

## Workflow

```bash
# 1. Extract topology from prod blueprint
cortical-v2-prep extract

# 2. Build MNIST / p-MNIST caches (gitignored artifacts/)
cortical-v2-prep build_mnist_cache --all-chunks   # p=16 and p=28 (recommended for V2)
# or: cortical-v2-prep build_mnist_cache --pixels-per-step 16 28

# 3. Verify + write REVIEW.md
cortical-v2-prep verify
```

Or: `python -m cortical_v2_prep.cli extract`

## Artifacts (gitignored)

| File | Content |
|------|---------|
| `topology.pt` | `n_per_bin`, `offsets`, `M`, `dale_sign`, labels, `N_raw` |
| `w_bio_blocks.pt` | Pre-signed blocks `(n_tgt, n_src)` |
| `manifest.json` | Hyperparameters, SHA256, conventions |
| `pmnist_cache_p{p}.pt` | Pre-permuted train/val/test sequences |

Chunk presets (784 pixels, no padding): `p=4` → `(N,196,4)`; `p=16` → `(N,49,16)`; `p=28` → `(N,28,28)`.

See [`REVIEW.md`](REVIEW.md) after `verify`.

## Interactive review

Open [`notebooks/01_artifact_review.ipynb`](notebooks/01_artifact_review.ipynb) (from `cortical_v2_prep/` or repo root) to inspect:

- `src_labels` from `manifest.json` / `topology.pt` (axis labels for all bin plots)
- Structural mask `M`, sign matrix, strength matrix
- log10(|W_bio|) dense preview (128×128 area downsample)
- p-MNIST cache digit gallery

CLI plots (same helpers as the notebook): `python plot_sign_matrix.py`, `python plot_strenght_matrix.py`.

After training, use [`nn_model/notebooks/03_run_dashboard.ipynb`](../nn_model/notebooks/03_run_dashboard.ipynb) for metrics.csv curves and learned plasticity.

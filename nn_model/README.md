# `nn_model` — Part I population-graph RNN (scaffold)

PyTorch-focused package for models driven by the production biological blueprint. Extraction outputs live under **`brain_data_extraction/data/generated/`** (gitignored); this package only **reads** them via `nn_model.config.default_blueprint_path()`.

## Do not mix environments

| Environment | Purpose |
|-------------|---------|
| **`parti_nn`** | **This** package: PyTorch, pytest, pandas, training/smoke tests. Create from [`environment.yml`](environment.yml) or [`requirements-cpu.txt`](requirements-cpu.txt). |
| **`bbp_env`** | Blue Brain / SONATA extraction only. **Do not** run `nn_model` tests or training with `bbp_env` or `.../bbp_env/bin/python` — it avoids breaking Blue Brain pins and keeps AI deps out of extraction. |

`pytest` is declared in **`environment.yml`** and **`requirements-cpu.txt`** and in **`pyproject.toml`** dependencies so it is part of the env definition, not something to `pip install` ad hoc before each run.

## Layout

- `src/nn_model/` — importable package: `config`, `blueprint`, `topology`, `initializers`, `bio_sparse_layer`, `rnn`, `pulse_rollout`, `challenges` (task-specific training on top of the RNN).
- `tests/` — unit tests plus [`tests/fixtures/toy_blueprint.csv`](tests/fixtures/toy_blueprint.csv) for CI without prod CSV.
- `run_tests.sh` — runs pytest with `PYTHONPATH=src`; **exits with an error if `bbp_env` is active**.

## Model V2 — cortically-gated residual GRU (p-MNIST)

End-to-end guide: [`../docs/GETTING_STARTED.md`](../docs/GETTING_STARTED.md). Notebook: [`notebooks/00_getting_started_v2.ipynb`](notebooks/00_getting_started_v2.ipynb).

| Topic | Doc |
|-------|-----|
| Methodology index | [`docs/v2_methodology_index.md`](docs/v2_methodology_index.md) |
| Training / grids | [`docs/v2_experiments.md`](docs/v2_experiments.md) |
| Engineering GRU baseline | [`docs/artificial_gru_benchmark.md`](docs/artificial_gru_benchmark.md) |

Prep (topology + cache): [`../cortical_v2_prep/`](../cortical_v2_prep/). Training outputs: [`runs/`](runs/) (gitignored).

```bash
PYTHONPATH=src python scripts/train_grid_v2_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_night --pixels-per-step 28 --device cuda --epochs 100
```

## One-time setup (`parti_nn`)

### Option A — CUDA (GPU)

```bash
cd PartI/nn_model
conda env create -f environment.yml    # creates env name: parti_nn (includes pytorch, pytest, …)
conda activate parti_nn
pip install -e . --no-deps               # register package; torch already from conda
# Optional: pip install -e ".[torch]"    # only if you skipped conda torch and need pip torch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Adjust `pytorch-cuda=12.4` in `environment.yml` if your NVIDIA driver needs another CUDA major ([pytorch.org](https://pytorch.org)).

### Option B — CPU only

```bash
conda create -n parti_nn python=3.11 pip
conda activate parti_nn
pip install -r requirements-cpu.txt      # torch (CPU) + numpy + pandas + pytest (pinned file)
pip install -e . --no-deps               # or: pip install -e .  (pulls numpy/pandas/pytest again; harmless)
```

## Tests (always under `parti_nn`)

```bash
conda activate parti_nn
cd PartI/nn_model
./run_tests.sh
# same as:  PYTHONPATH=src pytest tests -q -m "not slow"   (slow tests skipped unless RUN_SLOW_TESTS=1)
```

If the prod-run CSV is missing, blueprint tests **skip** (so CI without data still passes).

## Pre-training dynamics audit

Pulse protocol and per-bin time series (E/I-colored plot + CSV): `PYTHONPATH=src python scripts/check_rnn_dynamics.py` (see `--help`; requires `matplotlib`). The dynamics CLI smoke is `@pytest.mark.slow`; run it with `RUN_SLOW_TESTS=1 ./run_tests.sh` or `pytest tests/test_check_rnn_dynamics_cli.py -m slow`.

## Phase 2: fan-in normalization and global gain

Default dynamics use **mask-aware fan-in scaling** in [`BioSparseRecurrentLinear`](src/nn_model/bio_sparse_layer.py) (`fan_in_normalize=True`) and **`global_gain=0.1`** on the full pre-activation in [`BioBlockSparseRNN`](src/nn_model/rnn.py) (recurrent output + bias + input path, before `tanh`). To reproduce **Phase-1** unscaled behavior for comparison: pass **`--legacy-scale`** to `check_rnn_dynamics.py`, or `global_gain=1.0` and `fan_in_normalize=False` in `build_bio_block_sparse_rnn_from_blueprint`.

Sweep candidate gains (prints `max|pre|` and picks the largest `quiet_ok` gain in a configurable pre-activation band): `PYTHONPATH=src python scripts/find_stable_gain.py --help`.

**Phase 2.1 (spatial + population scaling):** `load_blueprint_matrices` now includes `sigma_dist`, `n_src`, and `n_tgt` (when present in the CSV). Use `--n-per-bin-mode biological` with `--lambda-scale`, `--n-min`, and `--max-total-neurons` to derive per-bin widths from `n_src` with a total-neuron cap; `--spatial-lambda` (µm, `>0`) is a **fallback** distance scale when pathway `sigma_dist` is missing or invalid.

**Blueprint-faithful conductance init (default):** block masses use per-pathway **`sqrt(n_synapses)`** scaling, **`exp(-mu_dist²/(2 sigma_dist²))`** when `sigma_dist` is valid (else `exp(-mu_dist/spatial_lambda)` if `spatial_lambda>0`), and **`sigma_weight`** for sampling spread (non-finite → `0.1`). Use **`--init-legacy`** on dynamics scripts to restore Phase-2 behavior (no multiplicity, no pathwise Gaussian; legacy `exp(-mu_dist/λ)` only when `λ>0`). Use **`--synapse-mult-cap`** to clamp the synapse count inside the square root (stability on prod-scale counts).

### Troubleshooting: `nan` in dynamics CSV / non-finite rollout

Combining default blueprint init (**`sqrt(n_synapses)`**), large **`--inh-gain`**, biological widths, and **`--global-gain`** can overflow **float32** recurrent pre-activations; the audit then writes **`nan`** for `mean_abs_h`. Mitigations (try in order): lower **`--global-gain`** or **`--inh-gain`**; pass **`--synapse-mult-cap`** (e.g. `1e4`–`1e6` to experiment); use **`--init-legacy`** to match older scaling; run **`find_stable_gain.py`** with the **same** `--init-legacy`, `--leak`, `--inh-gain`, and **`--synapse-mult-cap`** flags as `check_rnn_dynamics.py`. Use **`--fail-on-nonfinite`** to exit non-zero when the rollout detects non-finite `h` (stderr shows `first_bad_step` and `max_pre_at_first_bad`).

## Phase 3: leaky integrator and inhibitory gain

**State update (optional leak):** \(h_{t+1} = (1-\alpha)\odot h_t + \alpha\odot \tanh(\mathrm{pre}_t)\) with \(\mathrm{pre}_t=\gamma\,(W h_t + b + B u_t)\). Default **`leak_enabled=False`** sets \(\alpha=\mathbf{1}\), recovering Phase-2 behavior \(h_{t+1}=\tanh(\mathrm{pre}_t)\). With **`--leak`** on the audit CLIs, \(\alpha_b=\min(\Delta t/\tau_{m,b},1)\) per bin from cell class (`PC` / `PV` / `SST` / `VIP`) and nominal step **`--dt-ms`** (defaults: \(\tau_m\) 20 / 10 / 15 / 15 ms). **Do not confuse** blueprint mask threshold **`tau`** (`P_density > tau`) with membrane **`tau_m_*`**.

**Inhibitory gain:** outgoing weights from presynaptic bins with Dale \(\sigma_s=-1\) are scaled by **`inh_gain`** (default 1.0) after the sign, preserving inhibition sign while strengthening ISN-like stabilization when `inh_gain > 1`.

CLI flags: `check_rnn_dynamics.py` / `find_stable_gain.py` / `tune_equilibrium_gains.py` — `--leak`, `--dt-ms`, **`--tau-config`** (JSON from `brain_data_extraction/scripts/extract_membrane_tau.py`), per-class **`--tau-pc-ms`** … (optional overrides), **`--inh-gain`**, optional **`--leak-alpha-per-bin`**. **Precedence:** explicit `--tau-*-ms` overrides the JSON; otherwise values come from **`--tau-config`**, then env **`PARTI_TAU_M_JSON`**, then built-in defaults in [`tau_config.py`](src/nn_model/tau_config.py). **Do not confuse** blueprint mask threshold **`tau`** (`P_density > tau`) with membrane **`tau_m_*`**.

### Thesis operating parameters (2D gain grid)

`find_stable_gain.py` is a **1D** sweep over `global_gain` with a `quiet_ok` / `pre_max` band. For a **joint** search over **`global_gain` × `inh_gain`** under fixed thesis-like settings (leak on by default, biological `n_per_bin`, `synapse_mult_cap=1000`), use:

```bash
cd PartI/nn_model
conda activate parti_nn
PYTHONPATH=src python scripts/tune_equilibrium_gains.py --help
```

The script ranks pairs by a **drift stability** score: unweighted mean across bins of mean \(|h|\) at time `metric_t0` vs `metric_t1` (defaults **25** and **50**), with **lower** \(|m_{t1}-m_{t0}|\) better. Runs with non-finite rollouts rank last. It writes a sorted CSV (`--out-csv`) and prints a **WINNING** line for the best finite row. Optional **`--heatmap`** saves a 2D score image; **`--metric-t0` / `--metric-t1`** shorten the window for tests or cheap probes (then **`--steps`** must exceed both indices). **`--render-blueprint DIR`** delegates prod-style connectivity heatmaps to `brain_data_extraction/scripts/visualize_blueprint.py` (expects the full 256-row blueprint CSV).

**Workflow:** run the grid on your blueprint, note the winning `global_gain` and `inh_gain`, then re-run `check_rnn_dynamics.py` with the **same** pulse, leak, biological width, `init_legacy`, and `synapse_mult_cap` flags for the official dynamics figure.

## Phase 4: whisker-frequency discrimination (challenge module)

Two-class **discrete-time Poisson** thalamic drive \(u_t \in \{0,1\}\) with rates `hz_class0` vs `hz_class1` trains a **linear readout on L5_PC** (two logits). The RNN receives the same scalar drive in **L4 (primary)** and a **scaled copy in L5** (`secondary_input_scale`, default **0.125**) to mimic the small thalamic leak onto infragranular layers.

- Code: [`src/nn_model/challenges/whisker_frequency/`](src/nn_model/challenges/whisker_frequency/) (`stimulus`, `model`, `dataset`, `trainer`, `train_loop`, `sanity`, `plots`).
- **Presynaptic shuffle baseline:** `build_bio_block_sparse_rnn_from_blueprint(..., presynaptic_shuffle_seed=SEED)` permutes the presynaptic (row) axis of dense blueprint matrices via [`permute_presynaptic_bundle`](src/nn_model/blueprint.py) for a shuffled-topology control.
- **Psychometric:** after training, sweep accuracy vs **Δf** (symmetric rates around `f_mid`) with `psychometric_sweep` and `plot_psychometric`.

CLI (from `PartI/nn_model` with `parti_nn`):

```bash
PYTHONPATH=src python scripts/train_challenge_whisker_frequency.py --csv tests/fixtures/toy_blueprint.csv \\
  --output-dir plots/whisker_run --psychometric --shuffle   # omit --shuffle for biological wiring
```

Training logs: `whisker_freq_train.csv` / `whisker_freq_train.png`; checkpoint `whisker_freq_model.pt`; with `--psychometric`: `whisker_freq_psychometric.csv` / `.png`.

### Phase 4b — ICT training (multi-batch epochs, validation)

The whisker trainer runs **many batches per epoch**, a **fixed validation set** (never used for gradients), **best-val checkpoint** (`best_val_acc.pt`), optional early stopping, CUDA when available, and **temporal readout pooling** on L5_PC (`--readout-pool mean_full` default).

**Success gates (run in order):**

| Gate | Command | Target |
|------|---------|--------|
| G0 | `python scripts/sanity_whisker_stimulus_only.py` | acc > 85% (20 vs 40 Hz) |
| G1 | `python scripts/sanity_whisker_overfit.py` | single-batch acc → 95% |
| G2 | prod training below | val acc > 70% |
| G3 | bio vs shuffle psychometric | bio curve steeper than shuffle |

**Sanity scripts:**

```bash
python scripts/sanity_whisker_stimulus_only.py --hz-low 20 --hz-high 40 --steps 500
python scripts/sanity_whisker_overfit.py   # toy defaults
```

**S1 — true prod overfit** (fixed batch repeated; NOT `train_*` with `--batches-per-epoch 1`):

```bash
# B1: learning-friendly dynamics (topology unchanged)
python scripts/sanity_whisker_overfit.py \
  --csv ../brain_data_extraction/data/generated/prod-run/biological_blueprint.csv \
  --output-dir runs/overfit_prod_b1 \
  --hz-low 10 --hz-high 80 --steps 200 \
  --n-per-bin-mode biological --no-leak \
  --inh-gain 1.0 --global-gain 1.0 \
  --lr 0.1 --batch-size 16 --max-steps 2000 --device cuda --seed 42
```

**Prod training (after S1 passes):**

```bash
python scripts/train_challenge_whisker_frequency.py \
  --csv ../brain_data_extraction/data/generated/prod-run/biological_blueprint.csv \
  --output-dir runs/whisker_bio_v3 \
  --n-per-bin-mode biological --no-leak \
  --inh-gain 1.0 --global-gain 0.5 \
  --hz-low 20 --hz-high 40 --steps 200 \
  --batches-per-epoch 64 --stage1-epochs 15 --stage2-epochs 30 \
  --early-stop-patience 0 --readout-pool mean_full \
  --psychometric --seed 42
```

Psychometric `--f-mid` defaults to `(hz_low+hz_high)/2`. Shuffle: add `--shuffle --output-dir runs/whisker_shuffle_v3`.

**Warning:** `--batches-per-epoch 1` in the training CLI draws a **new random batch every epoch** — that is not single-batch overfit.

### Membrane τ regimes (document in thesis)

| Regime | How | Use when |
|--------|-----|----------|
| **Off** | `--no-leak` | Learning / overfit (topology-first) |
| **Literature** | `--leak` without `PARTI_TAU_M_JSON` | Mild dynamics (20/10/15/15 ms defaults) |
| **Extracted JSON** | `export PARTI_TAU_M_JSON=.../membrane_tau_ms.json` + `--leak` | Dynamics audit matching extraction |

Extracted SST/VIP τ are identical in the current JSON; literature defaults are fine for discrimination experiments.

Artifacts: `whisker_freq_train.csv`, `best_val_acc.pt`, `run_config.json`; overfit runs also write `fixed_batch.pt` and `overfit_summary.txt`.

## Phase 4c — permuted sequential MNIST (p-MNIST)

Long-range temporal benchmark: MNIST digits as a **causal** sequence of permuted pixels into L4. Continuous values in `[0, 1]` are scaled by **`--input-scale`** (default **0.1**) before injection so 784-step rollouts do not saturate `tanh`.

- Code: [`src/nn_model/challenges/permuted_mnist/`](src/nn_model/challenges/permuted_mnist/)
- Model doc: [`docs/permuted_mnist_model.md`](docs/permuted_mnist_model.md)

**Gates:**

| Gate | Command | Target |
|------|---------|--------|
| G0 | `python scripts/sanity_pmnist_g0.py` | sklearn val acc > 85% (non-temporal; permutation-invariant) |
| G1 | `python scripts/sanity_pmnist_overfit.py` | single-batch acc → 95% (toy blueprint) |
| G2 | `train_challenge_permuted_mnist.py` | val acc competitive with G0 |

**G0 note:** Flat logistic regression on all 784 permuted pixels is **not** a sequential baseline — permutation does not hurt it. The RNN must match or beat G0 under causal constraints.

```bash
PYTHONPATH=src python scripts/train_challenge_permuted_mnist.py \
  --csv tests/fixtures/toy_blueprint.csv \
  --output-dir runs/pmnist_toy \
  --dynamics-preset pmnist_learning --readout-pool last --h0-std 0 \
  --n-per-bin 2 --stage1-epochs 0 --stage2-epochs 2 --max-train-batches 20
```

Requires **torchvision**; Gate G0 also needs **scikit-learn** (`pip install scikit-learn`).

### Model V2 methodology docs

For the complete V2 explanation (architecture, training methodology, and decision rationale), see:

- [`docs/v2_methodology_index.md`](docs/v2_methodology_index.md)
- [`docs/v2_architecture.md`](docs/v2_architecture.md)
- [`docs/v2_training_methodology.md`](docs/v2_training_methodology.md)
- [`docs/v2_design_decisions.md`](docs/v2_design_decisions.md)

## Blueprint path

Default file: `brain_data_extraction/data/generated/prod-run/biological_blueprint.csv` (relative to Part I repo root).

Override:

```bash
export PARTI_BLUEPRINT_CSV=/path/to/biological_blueprint.csv
```

## Topology note

See [`../brain_data_extraction/docs/nn_topology.md`](../brain_data_extraction/docs/nn_topology.md) for tensor layout, Dale signs, and I/O bins.

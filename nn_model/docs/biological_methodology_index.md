# V2 Methodology Index

This documentation set explains **what Model V2 is**, **why key choices were made**, and **how to run/verify it**.

## Who should read what

- Thesis / methodology reader:
  1. `docs/v2_architecture.md`
  2. `docs/v2_mathematical_physics.md`
  3. `docs/v2_design_decisions.md`
  4. `docs/v2_training_methodology.md` (verification commands)
- Engineer / maintainer:
  1. `docs/v2_architecture.md` (module map + tensor contracts)
  2. `docs/v2_mathematical_physics.md` (equation-to-code mapping)
  3. `docs/v2_training_methodology.md` (loop behavior + artifacts)
  4. `docs/v2_design_decisions.md` (why constraints exist)

## Document map

- `docs/v2_architecture.md`: end-to-end model structure from artifacts to logits; module responsibilities and shape/device contracts.
- `docs/v2_mathematical_physics.md`: formal mathematical derivation of the recurrent core (`CorticallyGatedResidualGRUCell`) and code-faithfulness appendix.
- `docs/v2_training_methodology.md`: training/eval lifecycle, experiment outputs, device hygiene contract, grid/gatekeeper workflows, and failure diagnosis.
- `docs/v2_design_decisions.md`: critical decisions and trade-offs (readout mode, grid factors, gatekeeper policy, determinism, and device consistency fixes).

## Scope

- In scope: `src/nn_model_biological/*`, `scripts/train_grid_thesis.py`, `scripts/overfit_bio_pmnist.py`, and V2 experiment docs.
- Out of scope: V1/challenge implementations except short historical references used to justify V2 choices.

## Quick glossary

- `H`: total recurrent units in the stitched cortical state vector.
- Bin: a population group (for example `L23_PC`, `L23_PV`) with a contiguous slice in `h`.
- Thalamic drive: projected input sequence `x_seq[B,T,D] -> drive[B,T,H]` through masked `W_in`.
- Gatekeeper: fixed-batch overfit sanity run (Run 0 logic and strict standalone check).
- Readout pooling:
  - `last`: classify from final hidden state.
  - `mean_tail`: average pooled readout features over the last `K` steps, then classify.


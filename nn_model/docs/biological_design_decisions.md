# V2 Design Decisions

This document records critical V2 choices, why they were made, and which alternatives were rejected.

## 1) Readout pooling: `last` vs `mean_tail`

### Decision

- Support both:
  - `last`: classify from final hidden state.
  - `mean_tail`: average pooled readout features over last `K` steps.

### Why

- `last` is the canonical recurrent baseline and simplest to interpret.
- `mean_tail` reduces single-step sensitivity near sequence end while preserving causal processing.

### Alternative considered

- Full-sequence mean pooling.
- Rejected for default experiments because it blurs late-step salience too aggressively for this task framing.

## 2) Grid methodology: Runs A–D

### Decision

Use a small controlled grid:

- A: `p16`, `lr=1e-3`, `last`
- B: `p28`, `lr=1e-3`, `last`
- C: `p16`, `lr=3e-3`, `last`
- D: `p16`, `lr=1e-3`, `mean_tail`

`scripts/train_grid_thesis.py` now requires explicit `--epochs`.

### Why

- Keeps analysis interpretable: each run changes one main factor family (chunking, LR, pooling).
- Prevents accidental underpowered or inconsistent thesis runs by forcing epoch choice at launch.

### Alternative considered

- Broad hyperparameter search.
- Rejected for thesis baseline phase because attribution becomes ambiguous.

## 3) Device/data contract (CPU cache, explicit H2D)

### Decision

- Cache tensors always remain on CPU.
- `DataLoader` uses `pin_memory=True` only when training on CUDA.
- Transfer each batch via `batch_to_device`.

### Why

- Correct PyTorch semantics for pinned memory.
- Avoids crash class: pinning CUDA tensors.
- Maintains one canonical data movement point.

### Alternative considered

- Loading full cache directly on CUDA.
- Rejected due to pinning incompatibility and memory/runtime fragility.

## 4) Gatekeeper policy split (grid quick vs strict check)

### Decision

- Grid Run 0 default pass criterion: finite loss and `acc >= 0.25`.
- Strict mode (`--strict-gate`) and standalone overfit use high target (0.90/0.95).

### Why

- Grid is a throughput workflow; hard fixed-batch strictness should not block full sweep if learning is demonstrably above chance.
- Explicit strict path still enforces memorization capability when needed.

### Alternative considered

- One universal strict threshold for all contexts.
- Rejected because it increases false aborts in long production grids.

## 5) Overfit optimizer and stopping policy

### Decision

- Gatekeeper uses Adam, fixed batch, deterministic seed, and run-until-target-or-max-steps behavior.
- Defaults: `lr=1e-2`, `max_steps=2000`.

### Why

- Aligns with prior successful overfit methodology and avoids under-training at fixed short horizon.
- Step logging exposes learning trajectory instead of a single terminal metric.

### Alternative considered

- AdamW + short fixed steps (older path).
- Rejected after empirical stalls on CUDA despite finite training.

## 6) Deterministic gatekeeper runtime flags

### Decision

- In gatekeeper seeding helper:
  - `torch.backends.cudnn.deterministic = True`
  - `torch.backends.cudnn.benchmark = False`
  - optional TF32 disable

### Why

- Improves reproducibility for single-batch memorization diagnostics.
- Reduces run-to-run variance in strict sanity checks.

### Trade-off

- Slight potential speed loss during gatekeeper checks; acceptable because gatekeeper is diagnostic, not production throughput training.

## 7) Device consistency hardening in model assembly

### Decision

- Ensure assembled model, routing parameters, and buffers are explicitly moved to target device.
- Keep helper assertions available (`assert_model_on_device`) for tests/debug.

### Why

- Prevents mixed-device runtime failures in recurrent and routing paths.
- Makes failure modes obvious and testable.

## Non-goals

- Re-designing cortical update equations for new biological hypotheses.
- Broad architecture search beyond current V2 scaffold.
- Rewriting V1/challenge subsystems.
- Claiming gatekeeper as final task metric (it is a sanity/health check only).

## Related docs

- `docs/biological_methodology_index.md`
- `docs/v2_architecture.md`
- `docs/v2_mathematical_physics.md`
- `docs/v2_training_methodology.md`
- `docs/biological_experiments.md`


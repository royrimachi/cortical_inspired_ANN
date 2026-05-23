# V2 Architecture

Model V2 is a population-structured recurrent classifier for p-MNIST. The architecture keeps biological topology constraints from preparation artifacts while exposing a compact training interface.

## End-to-end dataflow

```mermaid
flowchart LR
  Artifacts["cortical_v2_prep artifacts"] --> Topology["V2Topology (CPU)"]
  Topology --> Assembly["PMNISTBioModel.from_artifacts"]
  Input["x_seq [B,T,D]"] --> Thalamus["ThalamicInputProjection (masked W_in)"]
  Thalamus --> Drives["drive [B,T,H]"]
  Drives --> Cell["CorticallyGatedResidualGRUCell unroll T"]
  Cell --> Readout["LaminarReadout (L23_PC + L5_PC)"]
  Readout --> Logits["logits [B,C]"]
```

## Module responsibilities

- `src/nn_model/v2/artifacts.py`
  - Loads `topology.pt`, `w_bio_blocks.pt`, and `manifest.json` on CPU.
  - Enforces artifact invariants (`column_vector` layout, presigned weights, no Dale reapplication).
- `src/nn_model/v2/bin_roles.py`
  - Maps labels to role bins (PV/SST/VIP/PC).
  - Builds masks and readout slices used by cell/thalamus/readout.
- `src/nn_model/v2/cortical_gru_cell.py`
  - Builds three gate stacks (`r`, `z`, `h`) from stitched biological connectivity.
  - Applies role-specific routing: PV for reset-like gate, SST-VIP antagonism for update-like gate, PC columns for candidate state.
  - Integrates with leak-scaled residual update.
- `src/nn_model/v2/routing.py`
  - `ThalamicInputProjection`: learnable masked `W_in[H,D]`, with hard row constraints.
  - `LaminarReadout`: classifier over concatenated `L23_PC` and `L5_PC`.
- `src/nn_model/v2/task_model.py`
  - Assembles full model from artifacts and config.
  - Runs temporal rollout with either `last` or `mean_tail` readout pooling.

## Assembly path

`PMNISTBioModel.from_artifacts(...)` performs:

1. Load topology/blocks from artifacts (`V2Topology`).
2. Instantiate `CorticallyGatedResidualGRUCell` on target device.
3. Build thalamic row mask from `L4_PC` and `L6_PC` bins.
4. Build readout slices from `L23_PC` and `L5_PC`.
5. Return fully device-moved model.

This sequence centralizes topology correctness and device consistency.

## Recurrent update (conceptual)

For each step:

- `r = sigmoid(W_r(h) + b_r)` with PV-routed columns.
- `z = sigmoid(W_z_sst(h) - W_z_vip(h) + b_z)`.
- `h_tilde = tanh(W_h(r * h) + drive + b_h)` with PC-routed columns.
- `delta_h = z * h_tilde - (1 - r) * h`
- `h_next = h + alpha * delta_h`

`alpha` is per-unit leak scaling derived from bin/class metadata.

## Tensor contracts

- Input sequence: `x_seq` shape `[B, T, D]`.
- Thalamic projection:
  - `W_in`: `[H, D]`
  - Output `drive`: `[B, T, H]`.
- Recurrent state:
  - `h_t`: `[B, H]`.
- Readout features:
  - `feat = concat(h[L23_PC], h[L5_PC])`: `[B, D_ro]`.
- Logits:
  - `[B, C]` with `C=10` for p-MNIST.

## Device invariants

- Topology/cache artifacts are loaded on CPU first.
- Model modules and tensors are moved to selected train device in assembly.
- In V2, device placement is explicit and verified by construction to avoid mixed CPU/CUDA tensors in recurrent math.

## Readout modes

- `last`: classify from final hidden state after full unroll.
- `mean_tail`: average pooled readout features over the last `K` steps (`readout_tail_steps`), then classify.

`mean_tail` smooths final-step sensitivity while preserving causal rollout.

## Related docs

- `docs/v2_mathematical_physics.md`
- `docs/v2_training_methodology.md`
- `docs/v2_design_decisions.md`


"""Model V2: cortically-gated residual GRU (isolated from V1 bio_sparse_layer)."""

from nn_model.v2.artifacts import V2Topology, load_v2_artifacts
from nn_model.v2.config import ReadoutPool, V2CellConfig, V2ModelConfig
from nn_model.v2.experiment import RunSpec, run_experiment, run_gatekeeper
from nn_model.v2.cortical_gru_cell import CorticallyGatedResidualGRUCell
from nn_model.v2.routing import LaminarReadout, ThalamicInputProjection
from nn_model.v2.task_model import PMNISTV2Model
from nn_model.v2 import eval as eval_module

__all__ = [
    "CorticallyGatedResidualGRUCell",
    "LaminarReadout",
    "PMNISTV2Model",
    "ThalamicInputProjection",
    "ReadoutPool",
    "RunSpec",
    "V2CellConfig",
    "V2ModelConfig",
    "run_experiment",
    "run_gatekeeper",
    "V2Topology",
    "load_v2_artifacts",
    "eval_module",
]

"""Population-graph RNN scaffolding (Part I blueprint-driven)."""

from nn_model.bio_sparse_layer import BioSparseRecurrentLinear
from nn_model.blueprint import (
    biological_n_per_bin,
    blueprint_summary,
    infer_num_bins,
    load_blueprint_dataframe,
    load_blueprint_matrices,
    n_src_per_bin,
    src_labels_per_bin,
    tgt_labels_per_bin,
)
from nn_model.initializers import initialize_block_parameters_conductance, inverse_softplus
from nn_model.pulse_rollout import analyze_stdout, rollout_mean_abs, rollout_with_pre_stats
from nn_model.rnn import BioBlockSparseRNN, build_bio_block_sparse_rnn_from_blueprint, build_leak_alpha_per_unit
from nn_model.topology import (
    block_mask_from_p_density,
    block_mask_topk_per_row,
    cell_class_from_bin_label,
    dale_sign_from_label,
    dale_sign_from_src_labels,
)

__version__ = "0.1.0"

__all__ = [
    "BioBlockSparseRNN",
    "BioSparseRecurrentLinear",
    "analyze_stdout",
    "biological_n_per_bin",
    "block_mask_from_p_density",
    "block_mask_topk_per_row",
    "blueprint_summary",
    "build_bio_block_sparse_rnn_from_blueprint",
    "build_leak_alpha_per_unit",
    "cell_class_from_bin_label",
    "dale_sign_from_label",
    "dale_sign_from_src_labels",
    "infer_num_bins",
    "initialize_block_parameters_conductance",
    "inverse_softplus",
    "load_blueprint_dataframe",
    "load_blueprint_matrices",
    "n_src_per_bin",
    "rollout_mean_abs",
    "rollout_with_pre_stats",
    "src_labels_per_bin",
    "tgt_labels_per_bin",
]

"""Permuted sequential MNIST (p-MNIST) challenge on BioBlockSparseRNN."""

from nn_model.challenges.permuted_mnist.model import build_pmnist_task_model
from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel
from nn_model.challenges.permuted_mnist.train_loop import (
    PMNISTTrainConfig,
    train_permuted_mnist,
)

__all__ = [
    "PMNISTTrainConfig",
    "PMNISTBioTaskModel",
    "build_pmnist_task_model",
    "train_permuted_mnist",
]

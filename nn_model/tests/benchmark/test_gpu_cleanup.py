"""GPU cleanup helper."""

from __future__ import annotations

from nn_model.benchmark.gpu_cleanup import release_gpu_memory


def test_release_gpu_memory_no_crash() -> None:
    release_gpu_memory(synchronize=False)

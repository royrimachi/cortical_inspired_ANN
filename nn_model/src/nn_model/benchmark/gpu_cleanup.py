"""Release GPU memory between sequential training jobs."""

from __future__ import annotations

import gc


def release_gpu_memory(*, synchronize: bool = True) -> None:
    """Drop Python refs and clear the CUDA allocator cache."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            if synchronize:
                torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass

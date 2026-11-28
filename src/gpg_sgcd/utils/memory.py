"""Memory and CUDA cache cleanup utilities."""

from __future__ import annotations

import gc


def release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

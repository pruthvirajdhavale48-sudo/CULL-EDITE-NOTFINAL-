"""Shared helpers for the hair-matting module: exceptions, logging, device selection, timing."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Optional

log = logging.getLogger("cullandedit.hair_matting")


# --- clean, typed exceptions (STEP 10) ------------------------------------- #
class HairMattingError(Exception):
    """Base error for the hair-matting module."""


class ModelNotFoundError(HairMattingError):
    """No P3M weights found on disk."""


class ModelLoadError(HairMattingError):
    """Weights exist but could not be loaded (corrupt / wrong format)."""


class InvalidImageError(HairMattingError):
    """Input is not a usable HxWx3 uint8 RGB image."""


# --- device selection (STEP 4) --------------------------------------------- #
def pick_device(use_gpu: bool = True, force_cpu: bool = False) -> str:
    """Fastest available device: CUDA > MPS > CPU. `force_cpu` overrides (some TorchScript ops are
    unsupported on MPS). `use_gpu=False` also forces CPU."""
    if force_cpu or not use_gpu:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def memory_mb(device: str) -> Optional[float]:
    """Approx. allocated memory on the device in MB (best-effort; None if unavailable)."""
    try:
        import torch
        if device == "cuda":
            return torch.cuda.memory_allocated() / 1e6
        import os
        import resource
        # RSS on unix (CPU/MPS share host RAM)
        _ = os
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if _is_mac() else 1e3)
    except Exception:  # noqa: BLE001
        return None


def _is_mac() -> bool:
    import sys
    return sys.platform == "darwin"


@contextmanager
def timer(label: str):
    """Log wall-clock time for a block (STEP 11)."""
    t0 = time.perf_counter()
    yield
    log.info("%s: %.1f ms", label, (time.perf_counter() - t0) * 1000)

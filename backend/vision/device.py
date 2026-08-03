"""Device + precision helpers shared by every vision module (spec §13).

One place decides CUDA vs Apple-Metal (MPS) vs CPU, and whether FP16/autocast is safe. Modules
call `resolve_device()` and `autocast()` so the GPU/MPS/CPU + FP16 behaviour is consistent and
tunable from `VisionConfig` without each module re-implementing it.
"""
from __future__ import annotations

import contextlib
from typing import Optional


def resolve_device(pref: str = "auto") -> str:
    """'auto' -> cuda, else mps, else cpu. An explicit choice downgrades to cpu if that backend
    isn't available, so a config can never crash a run."""
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return "cpu"
    if pref in ("cuda", "auto") and torch.cuda.is_available():
        return "cuda"
    if pref in ("mps", "auto") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if pref in ("cuda", "mps"):
        return "cpu"
    return "cpu"


def use_fp16(device: str, want: bool) -> bool:
    """FP16 is honoured on CUDA only. MPS half-precision is uneven and CPU FP16 is slower, so we
    keep those FP32 regardless of `want` — matching the project's measured-stability preference."""
    return bool(want and device == "cuda")


@contextlib.contextmanager
def autocast(device: str, enabled: bool):
    """Mixed-precision context that no-ops off CUDA."""
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        yield
        return
    if enabled and device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            yield
    else:
        yield


def onnx_providers(device: str) -> list:
    """ORT provider chain for a device (ONNX-where-possible, spec §13)."""
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "mps":
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

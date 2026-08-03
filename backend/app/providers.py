"""ONNX Runtime execution-provider selection with automatic fallback.

Fallback chain (NON-NEGOTIABLE ORDER):
    TensorRT -> CUDA -> DirectML -> CoreML -> CPU

The selected provider is logged at startup. When onnxruntime is not installed
(e.g. Python builds without a wheel), this module degrades to a CPU-only stub so
the rest of the service still boots and the pipeline logic remains testable.
"""
from __future__ import annotations

import logging
from typing import List

log = logging.getLogger("cullandedit.providers")

# Priority order. Names match onnxruntime's provider identifiers exactly.
PROVIDER_PRIORITY: List[str] = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",  # DirectML (Windows)
    "CoreMLExecutionProvider",  # macOS
    "CPUExecutionProvider",
]

_HUMAN = {
    "TensorrtExecutionProvider": "TensorRT",
    "CUDAExecutionProvider": "CUDA",
    "DmlExecutionProvider": "DirectML",
    "CoreMLExecutionProvider": "CoreML",
    "CPUExecutionProvider": "CPU",
}


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def available_providers() -> List[str]:
    """Providers actually available on this machine, in priority order."""
    if not onnxruntime_available():
        return ["CPUExecutionProvider"]
    import onnxruntime as ort

    present = set(ort.get_available_providers())
    ordered = [p for p in PROVIDER_PRIORITY if p in present]
    # Guarantee CPU is always a terminal fallback.
    if "CPUExecutionProvider" not in ordered:
        ordered.append("CPUExecutionProvider")
    return ordered


def preferred_provider() -> str:
    return available_providers()[0]


def provider_chain_for_session() -> List[str]:
    """The full ordered list handed to an InferenceSession so ORT itself falls
    back node-by-node if a provider cannot service an op."""
    return available_providers()


def log_startup_provider() -> str:
    """Log and return the human-readable selected provider. Call once at boot."""
    if not onnxruntime_available():
        log.warning(
            "onnxruntime not installed — inference disabled, running CPU stub. "
            "Selected provider: CPU (stub)"
        )
        return "CPU (stub)"
    chain = available_providers()
    human = _HUMAN.get(chain[0], chain[0])
    log.info("ONNX Runtime provider chain: %s", " -> ".join(_HUMAN.get(p, p) for p in chain))
    log.info("Selected execution provider: %s", human)
    return human

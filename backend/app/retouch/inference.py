"""Backend selection and inference helpers — the ONE place that decides where tensors run.

Priority when device="auto":  CUDA -> DirectML -> Apple Metal (MPS) -> CPU.
FP16 is used on GPU backends when enabled; CPU always runs FP32 (FP16 on CPU is slower/unsafe).
Heavy imports (torch, torch_directml) are LAZY so `import app.retouch` never drags in torch.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from .config import CONFIG

log = logging.getLogger("cullandedit.retouch.inference")


@dataclass(frozen=True)
class Backend:
    device: str          # torch device string: "cuda" | "dml" | "mps" | "cpu"
    kind: str            # "cuda" | "directml" | "metal" | "cpu"
    fp16: bool
    name: str            # human-readable

    @property
    def is_gpu(self) -> bool:
        return self.kind != "cpu"


@lru_cache(maxsize=1)
def select_backend() -> Backend:
    """Probe available accelerators once and cache. Never raises — the worst case is CPU."""
    want = (CONFIG.device or "auto").lower()
    fp16 = bool(CONFIG.fp16)

    def cpu() -> Backend:
        return Backend("cpu", "cpu", False, "CPU (FP32)")

    try:
        import torch
    except Exception:
        log.warning("torch not importable — retouch inference will not run until it is installed")
        return cpu()

    # Explicit override wins (still validated so a bad value falls back cleanly).
    if want in ("cpu",):
        return cpu()
    if want in ("cuda",) and torch.cuda.is_available():
        return Backend("cuda", "cuda", fp16, f"CUDA · {torch.cuda.get_device_name(0)}")
    if want in ("mps", "metal") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return Backend("mps", "metal", fp16, "Apple Metal (MPS)")
    if want in ("dml", "directml"):
        dev = _try_directml()
        if dev is not None:
            return Backend(dev, "directml", fp16, "DirectML")

    # Auto: CUDA -> DirectML -> Metal -> CPU
    if torch.cuda.is_available():
        return Backend("cuda", "cuda", fp16, f"CUDA · {torch.cuda.get_device_name(0)}")
    dev = _try_directml()
    if dev is not None:
        return Backend(dev, "directml", fp16, "DirectML")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return Backend("mps", "metal", fp16, "Apple Metal (MPS)")
    return cpu()


def _try_directml() -> Optional[str]:
    """DirectML (Windows AMD/Intel/NVIDIA via torch-directml). Returns a device string or None."""
    try:
        import torch_directml  # type: ignore
        if torch_directml.is_available():
            return torch_directml.device()  # a torch device object; torch accepts it directly
    except Exception:
        return None
    return None


def autocast(backend: Backend):
    """Context manager for mixed precision on the chosen backend (no-op on CPU)."""
    import contextlib
    if not backend.fp16 or not backend.is_gpu:
        return contextlib.nullcontext()
    import torch
    amp_device = "cuda" if backend.kind == "cuda" else "cpu"  # MPS/DML autocast via cpu-typed AMP off
    if backend.kind == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    # MPS / DirectML: autocast support is spotty; fall back to full precision to stay correct.
    return contextlib.nullcontext()


def iter_tiles(h: int, w: int, tile: int, overlap: int = 32):
    """Yield (y0, y1, x0, x1) tiles covering an image, with overlap — for VRAM-bounded models.
    tile<=0 yields the whole image as one tile."""
    if tile <= 0 or (h <= tile and w <= tile):
        yield (0, h, 0, w)
        return
    step = max(1, tile - overlap)
    ys = list(range(0, max(1, h - overlap), step))
    xs = list(range(0, max(1, w - overlap), step))
    for y0 in ys:
        for x0 in xs:
            yield (y0, min(h, y0 + tile), x0, min(w, x0 + tile))


def describe() -> str:
    b = select_backend()
    return f"{b.name}{' · FP16' if b.fp16 else ''}"

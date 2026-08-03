"""DINOv2 feature extractor (spec §4) — reuses the project's frozen DINOv2-Large encoder.

Returns the 1024-d global embedding, frozen (fine-tuning is a later, measured step). Graceful:
None when the backbone isn't available, and the fusion masks that modality out.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class DINOv2Features:
    def __init__(self, model_id: str = "facebook/dinov2-large", device: str = "auto"):
        from editor.config import HF_CACHE
        from editor.encoders.dinov2 import DINOv2Encoder
        self._enc = DINOv2Encoder(model_id=model_id, device=device, cache_dir=HF_CACHE)

    @property
    def available(self) -> bool:
        return self._enc.available

    @property
    def dim(self) -> int:
        return self._enc.dim or 1024

    def embed(self, images: Sequence) -> Optional[np.ndarray]:
        v = self._enc.embed(images)
        if v is None:
            return None
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

"""SigLIP2-Large encoder (Phase 1, priority 2).

SigLIP2 adds scene/semantic understanding (image-text pretraining). We take the projected
IMAGE embedding via `get_image_features` (the standard SigLIP image vector); if that is not
present we fall back to the vision tower's pooled output. Frozen; dimension read at runtime.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import HFVisionEncoder


class SigLIP2Encoder(HFVisionEncoder):
    name = "siglip2"

    def __init__(self, model_id: str = "google/siglip2-large-patch16-256", device: str = "auto",
                 amp: bool = True, cache_dir: Optional[Path] = None, batch_size: int = 16):
        super().__init__(model_id, device=device, amp=amp, cache_dir=cache_dir,
                         batch_size=batch_size)

    def _pool(self, model, inputs):
        # SigLIP is a dual encoder — call the image path directly rather than forward() (which
        # would want text inputs too). get_image_features returns the projected image vector.
        if hasattr(model, "get_image_features"):
            return self._coerce(model.get_image_features(**inputs), cls=False)
        vm = getattr(model, "vision_model", model)
        return self._coerce(vm(**inputs), cls=False)

"""DINOv2-Large encoder (Phase 1, priority 1).

Self-supervised ViT features — the strongest general visual descriptor. Pooled as the CLS
token (DINOv2 exposes it as `pooler_output`). Frozen; ~1024-d for the Large variant (read at
runtime, not assumed).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import HFVisionEncoder


class DINOv2Encoder(HFVisionEncoder):
    name = "dinov2"

    def __init__(self, model_id: str = "facebook/dinov2-large", device: str = "auto",
                 amp: bool = True, cache_dir: Optional[Path] = None, batch_size: int = 16):
        super().__init__(model_id, device=device, amp=amp, cache_dir=cache_dir,
                         batch_size=batch_size)

"""Scene + wedding-event recognition via SigLIP2 (spec §10, §11). Weights download from HF."""
from __future__ import annotations

from .siglip2 import SigLIP2Scene, get_scene_model

__all__ = ["SigLIP2Scene", "get_scene_model"]

"""Production hair-matting module (P3M-Net) for the AI retouch pipeline.

Public API (STEP 13):
    from app.ai.hair_matting import HairMatting
    HairMatting.initialize()
    result = HairMatting.predict(rgb_image)      # -> HairMatteResult | None
    HairMatting.is_loaded(); HairMatting.unload()

`result` exposes: alpha (soft matte 0..1), hair_mask (wispy edge band), binary, confidence.
These are reusable by downstream stray-hair detection and inpainting modules.
"""
from .config import HairMattingSettings, load_settings
from .postprocess import HairMatteResult
from .predict import HairMatting
from .utils import (
    HairMattingError,
    InvalidImageError,
    ModelLoadError,
    ModelNotFoundError,
)

__all__ = [
    "HairMatting", "HairMatteResult", "HairMattingSettings", "load_settings",
    "HairMattingError", "ModelNotFoundError", "ModelLoadError", "InvalidImageError",
]

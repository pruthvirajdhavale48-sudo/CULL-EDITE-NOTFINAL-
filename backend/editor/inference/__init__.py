"""Phase 7 — inference: RAW/preview + metadata -> develop parameters -> catalog/XMP.

`EditPredictor` turns an image into the full slider recipe (lazy backbones, batch-capable).
`write_develop_xmp` emits a Camera-Raw XMP sidecar from that recipe using the develop schema's
own crs keys — additive, and it never touches the existing catalog writer. White balance is
DEFERRED to WB V4 by default (temp/tint are skipped on write), honouring the "don't break WB"
rule; catalog writing composes with the existing `app.delivery` path unchanged.
"""
from __future__ import annotations

from .predictor import EditPredictor
from .writer import write_develop_xmp

__all__ = ["EditPredictor", "write_develop_xmp"]

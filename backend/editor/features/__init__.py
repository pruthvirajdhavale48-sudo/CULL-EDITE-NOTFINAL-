"""Phase 2 — non-visual features (metadata + handcrafted) and the full assembler.

The handcrafted + metadata families are REUSED from the measured V4 white-balance extractor
(`app.wb.v4.feature_extractor`) — histograms (RGB/HSV/LAB), clipping, illuminant estimators,
skin/face statistics, neutral regions, scene brightness, camera/lens one-hot + shooting
scalars. `extras.py` adds the remaining Phase-2 items (sky %, indoor/outdoor, golden hour,
white/black %, dimensions/orientation). The assembler concatenates everything, and — at the
top level — the DINOv2+SigLIP2 visual embedding.
"""
from __future__ import annotations

from .assembler import FeatureAssembler, TabularExtractor

__all__ = ["FeatureAssembler", "TabularExtractor"]

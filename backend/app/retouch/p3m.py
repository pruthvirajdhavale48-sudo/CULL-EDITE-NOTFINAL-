"""Compatibility adapter: routes the retouch pipeline's matting calls to the production
`app.ai.hair_matting` module (STEP 8 integration).

Historically the retouch pipeline used `get_p3m().matte(image, long_edge)`. That surface is kept
intact so callers (flyaway.py) need no change — it now delegates to the singleton HairMatting API,
which is the single source of truth for hair matting (device selection, tiling, high-res refine,
the four outputs, logging, error handling).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..ai.hair_matting import HairMatting

log = logging.getLogger("cullandedit.retouch.p3m")


class P3MMatte:
    """Thin adapter preserving the old interface used across the retouch pipeline."""

    def available(self) -> bool:
        return HairMatting.is_available()

    def matte(self, image: np.ndarray, long_edge: int = 1024) -> Optional[np.ndarray]:
        """Return the soft alpha matte (float32 [H,W] in [0,1]) at the input size, or None."""
        res = HairMatting.predict(image, long_edge=long_edge)
        return res.alpha if res is not None else None

    def predict(self, image: np.ndarray, long_edge: int = 1024):
        """Full result (alpha + hair_mask + binary + confidence) for downstream modules."""
        return HairMatting.predict(image, long_edge=long_edge)


_P3M: Optional[P3MMatte] = None


def get_p3m() -> P3MMatte:
    global _P3M
    if _P3M is None:
        _P3M = P3MMatte()
    return _P3M

"""Hair step — prefers FireRed-Image-Edit; falls back to inpainting the strays.

Cleans flyaway / stray / loose hairs within the stray-hair mask only; the hairstyle is preserved
because work is confined to that thin region, not the whole head. FireRed is the preferred model
(never substituted by another *model*). When it is not loadable here — e.g. a 57 GB diffusion
model cannot fit a 17 GB Mac — the strays are removed by classical inpainting instead, so the
step still does its job. The message states which path ran.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .firered_adapter import FireRedAdapter

log = logging.getLogger("cullandedit.retouch.hair")


class HairAdapter:
    def __init__(self, firered: Optional[FireRedAdapter] = None):
        self.firered = firered or FireRedAdapter()

    def available(self) -> bool:
        return self.firered.is_available()

    def status(self) -> dict:
        s = self.firered.status()
        if self.firered.runnable_here():
            s["message"] = "Hair: FireRed ready"
            s["engine"] = "firered"
        elif self.available():
            s["message"] = "Hair: LaMa stray removal (FireRed too large for this machine)"
            s["engine"] = "lama"
        else:
            s["message"] = "Hair: LaMa stray removal (FireRed not installed)"
            s["engine"] = "lama"
        s["runnable"] = True
        return s

    def cleanup(self, image: np.ndarray, stray_hair_mask: np.ndarray,
                strength: float = 0.5) -> tuple:
        """Returns (image, applied, message)."""
        # 1) preferred model — only attempt when it can actually load on this machine.
        if self.firered.runnable_here():
            out = self.firered.infer(image, stray_hair_mask, strength=float(strength))
            if out is not None and not np.array_equal(out, image):
                return out, True, "Hair: FireRed"
            log.info("FireRed returned no change — inpainting strays instead")
        # 2) algorithmic fallback — remove strays by inpainting the thin mask.
        try:
            out = _inpaint_strays(image, stray_hair_mask, float(strength))
            if out is None:
                return image, False, "Hair: no strays to clean"
            return out, True, "Hair: inpaint strays (algorithmic)"
        except Exception as e:  # noqa: BLE001
            log.warning("stray-hair inpaint failed (%s) — hair step passthrough", e)
            return image, False, f"Hair step error: {e}"


def _inpaint_strays(image: np.ndarray, stray_mask: np.ndarray, strength: float):
    """Telea-inpaint the thin stray-hair pixels so flyaways over skin/background disappear."""
    import cv2
    m = (stray_mask > 0).astype(np.uint8)
    if m.sum() < 8:
        return None
    # Grow slightly with strength so the whole thin strand (not just its core) is covered.
    grow = 1 + int(round(2 * float(np.clip(strength, 0, 1))))
    m = cv2.dilate(m, np.ones((grow, grow), np.uint8))
    return cv2.inpaint(image, m, 3, cv2.INPAINT_TELEA)

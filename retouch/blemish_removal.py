"""STEP 4 — blemish removal (texture-preserving inpainting).

Uses big-LaMa (reused via the model bundle) on the blemish mask only, cropped to the affected
region for speed, then feather-blended so surrounding pores/texture stay pixel-exact. Falls back to
OpenCV Telea inpainting when LaMa isn't available. LaMa hallucinates plausible skin texture rather
than blurring, so pores are preserved and there is no repeated-patch look.
"""
from __future__ import annotations

import logging

import numpy as np

from .models import ModelBundle

log = logging.getLogger("retouch.blemish_removal")


def remove(image_rgb: np.ndarray, blemish_mask: np.ndarray, models: ModelBundle) -> np.ndarray:
    import cv2
    mask = blemish_mask.astype(bool)
    if mask.sum() == 0:
        return image_rgb
    filled = _lama_or_telea(image_rgb, mask, models)
    # feather so the repair blends with surrounding texture; outside the feather stays original
    m = cv2.GaussianBlur((cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
                          .astype(np.float32)), (0, 0), 2)[..., None]
    out = (image_rgb.astype(np.float32) * (1 - m) + filled.astype(np.float32) * m)
    return np.clip(out, 0, 255).astype(np.uint8)


def _lama_or_telea(image_rgb: np.ndarray, mask: np.ndarray, models: ModelBundle) -> np.ndarray:
    import cv2
    lama = models.lama()
    if lama is not None:
        try:
            # crop to a padded bbox of the mask (LaMa's FFT is costly at full res)
            ys, xs = np.where(mask)
            h, w = image_rgb.shape[:2]
            ctx = 48
            y0, y1 = max(0, ys.min() - ctx), min(h, ys.max() + 1 + ctx)
            x0, x1 = max(0, xs.min() - ctx), min(w, xs.max() + 1 + ctx)
            crop = image_rgb[y0:y1, x0:x1]
            cmask = mask[y0:y1, x0:x1].astype(np.uint8)
            out = image_rgb.copy()
            out[y0:y1, x0:x1] = lama(crop, cmask)
            return out
        except Exception as e:  # noqa: BLE001
            log.info("LaMa inpaint failed (%s) — Telea fallback", e)
    return cv2.inpaint(image_rgb, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)

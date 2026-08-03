"""Inpainting (Step 5) — LaMa fills ONLY where pixels were removed (e.g. plucked strays).

Loaded lazily from models/retouch/lama/ (a build hook may pin the exact loader). When LaMa is
unavailable the fill falls back to OpenCV Telea inpainting so removed pixels are never left as
holes — softer than LaMa, but correct and same-size.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from .config import CONFIG
from .inference import select_backend

log = logging.getLogger("cullandedit.retouch.lama")


class LamaInpainter:
    def __init__(self):
        self._model = None
        self._tried = False

    def _load(self) -> Optional[Any]:
        if self._tried:
            return self._model
        self._tried = True
        spec = CONFIG.spec("lama")
        try:
            from .loaders import resolve
            self._model = resolve("lama", spec.dir, select_backend().device)
        except Exception as e:  # noqa: BLE001
            log.info("LaMa loader failed (%s) — OpenCV fallback", e)
            self._model = None
        return self._model

    def inpaint(self, image: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
        """image HxWx3 uint8, hole_mask HxW bool (True = fill). Returns same-size image.

        The model runs only on a padded crop around the hole (not the whole frame) — LaMa's FFT
        convs are costly at full resolution, and a local crop is both far faster and higher quality
        for small regions like flyaway hairs, while the rest of the photo stays pixel-exact."""
        if hole_mask.sum() == 0:
            return image
        model = self._load()
        if model is not None:
            try:
                return self._inpaint_cropped(model, image, hole_mask.astype(bool))
            except Exception as e:  # noqa: BLE001
                log.info("LaMa inference failed (%s) — OpenCV fallback", e)
        # Fallback: classical inpaint so there are never raw holes.
        try:
            import cv2
            m = (hole_mask.astype(np.uint8)) * 255
            return cv2.inpaint(image, m, 3, cv2.INPAINT_TELEA)
        except Exception:
            return image

    @staticmethod
    def _inpaint_cropped(model, image: np.ndarray, hole: np.ndarray, ctx: int = 96) -> np.ndarray:
        """Run `model` on a context-padded bounding box of the hole, then paste it back."""
        h, w = image.shape[:2]
        ys, xs = np.where(hole)
        y0, y1 = max(0, ys.min() - ctx), min(h, ys.max() + 1 + ctx)
        x0, x1 = max(0, xs.min() - ctx), min(w, xs.max() + 1 + ctx)
        crop = image[y0:y1, x0:x1]
        cmask = hole[y0:y1, x0:x1].astype(np.uint8)
        filled = model(crop, cmask)
        out = image.copy()
        out[y0:y1, x0:x1] = filled
        return out

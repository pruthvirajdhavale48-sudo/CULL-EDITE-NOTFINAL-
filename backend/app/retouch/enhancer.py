"""Enhancement (Steps 6-7) — CodeFormer and RealESRGAN, each GATED so they run only when needed.

CodeFormer  : runs ONLY when the face quality score is below the threshold (soft/low-detail
              faces). Skipped on already-sharp faces so it can't scrub texture.
RealESRGAN  : runs ONLY when the image's long edge is below the resolution threshold.

Both are loaded lazily and cached. When a model isn't installed the step is a safe passthrough.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from .config import CONFIG
from .inference import select_backend

log = logging.getLogger("cullandedit.retouch.enhancer")


def face_quality(image: np.ndarray, face_mask: Optional[np.ndarray] = None) -> float:
    """0..1 sharpness/quality proxy on the face region (variance-of-Laplacian, normalised)."""
    try:
        import cv2
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if face_mask is not None and face_mask.any():
            ys, xs = np.where(face_mask)
            g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        v = cv2.Laplacian(g, cv2.CV_64F).var()
        return float(np.clip(1.0 - np.exp(-v / 300.0), 0.0, 1.0))
    except Exception:
        return 1.0


class Enhancer:
    def __init__(self):
        self._cf = None
        self._esr = None
        self._cf_tried = self._esr_tried = False

    # --- CodeFormer (quality-gated, per-face) ------------------------------- #
    def maybe_restore_face(self, image: np.ndarray, face_mask: Optional[np.ndarray] = None,
                           boxes: Optional[list] = None) -> tuple:
        """Restore EACH face crop (CodeFormer needs a face-filling 512 input, not the whole frame),
        gated per-face on quality, then feather it back so there's no box seam and the rest of the
        frame (background/resolution) is untouched."""
        model = self._codeformer()
        if model is None:
            return image, False, "CodeFormer not installed"
        H, W = image.shape[:2]
        rects = list(boxes) if boxes else []
        if not rects and face_mask is not None and face_mask.any():
            ys, xs = np.where(face_mask)
            rects = [(xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min())]
        if not rects:
            return image, False, "CodeFormer: no face"
        out = image.copy()
        done = skipped = 0
        for (x, y, w, h) in rects:
            pad = int(max(w, h) * 0.30)
            x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
            x1, y1 = min(W, int(x) + int(w) + pad), min(H, int(y) + int(h) + pad)
            crop = image[y0:y1, x0:x1]
            if crop.size == 0 or min(crop.shape[:2]) < 32:
                continue
            if face_quality(crop) >= CONFIG.codeformer_quality_threshold:
                skipped += 1
                continue
            try:
                restored = model(crop)
            except Exception as e:  # noqa: BLE001
                log.info("CodeFormer failed on a face (%s)", e)
                continue
            out[y0:y1, x0:x1] = _feather_paste(out[y0:y1, x0:x1], restored)
            done += 1
        if done == 0:
            return image, False, f"CodeFormer skipped ({skipped} sharp face(s))"
        return out, True, f"CodeFormer restored {done} face(s)"

    # --- RealESRGAN (resolution-gated) -------------------------------------- #
    def maybe_upscale(self, image: np.ndarray) -> tuple:
        long_edge = max(image.shape[:2])
        if long_edge >= CONFIG.realesrgan_min_long_edge:
            return image, False, f"RealESRGAN skipped (long edge {long_edge}px)"
        model = self._realesrgan()
        if model is None:
            return image, False, "RealESRGAN not installed"
        try:
            out = model(image)
            return out, True, "RealESRGAN applied"
        except Exception as e:  # noqa: BLE001
            log.info("RealESRGAN failed (%s)", e)
            return image, False, "RealESRGAN error"

    # --- lazy loaders (build-hook seams) ------------------------------------ #
    def _codeformer(self) -> Optional[Any]:
        if self._cf_tried:
            return self._cf
        self._cf_tried = True
        self._cf = _load_hook(CONFIG.spec("codeformer").dir)
        return self._cf

    def _realesrgan(self) -> Optional[Any]:
        if self._esr_tried:
            return self._esr
        self._esr_tried = True
        self._esr = _load_hook(CONFIG.spec("realesrgan").dir)
        return self._esr


def _feather_paste(dst: np.ndarray, src: np.ndarray, border: float = 0.16) -> np.ndarray:
    """Blend `src` over `dst` (same shape) with a cosine-feathered border so the restored face
    crop has no visible rectangle seam against the surrounding frame."""
    import cv2
    if src.shape != dst.shape:
        src = cv2.resize(src, (dst.shape[1], dst.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    h, w = dst.shape[:2]
    def ramp(n):
        b = max(1, int(n * border))
        r = np.ones(n, dtype=np.float32)
        edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, b)))   # 0..1 cosine
        r[:b] = edge
        r[-b:] = edge[::-1]
        return r
    m = np.outer(ramp(h), ramp(w))[..., None]
    return np.clip(dst.astype(np.float32) * (1 - m) + src.astype(np.float32) * m, 0, 255).astype(np.uint8)


def _load_hook(model_dir) -> Optional[Any]:
    """Resolve a runnable model: user build.py wins, else the built-in default loader, else None."""
    from .loaders import resolve
    return resolve(model_dir.name, model_dir, select_backend().device)

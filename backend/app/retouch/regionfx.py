"""Per-region cosmetic ops driven by the granular sliders (teeth, eyes, face brighten).

Each op is confined to a BiSeNet region and feathered so there are no hard edges, and each is a
no-op at slider=0. These are deliberately gentle, physically-plausible adjustments (luminance /
saturation / local smoothing) — not generative — so identity and realism are preserved. All take
0..100 slider values.
"""
from __future__ import annotations

import numpy as np


def _feather(mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)[..., None]


def _apply(img: np.ndarray, edited: np.ndarray, mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    m = _feather(mask, sigma)
    return np.clip(img.astype(np.float32) * (1 - m) + edited.astype(np.float32) * m, 0, 255).astype(np.uint8)


def teeth(image: np.ndarray, label_map: np.ndarray, brighten: int = 0, whiten: int = 0) -> np.ndarray:
    """Brighten (luminance) and whiten (remove yellow) the mouth interior — class 11."""
    if brighten <= 0 and whiten <= 0:
        return image
    import cv2
    mask = (label_map == 11)
    if mask.sum() < 30:
        return image
    b, w = brighten / 100.0, whiten / 100.0
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    L2 = np.clip(L + 40 * b, 0, 255)                 # lift lightness
    B2 = B - (B - 128) * (0.6 * w)                   # pull yellow (b*) toward neutral
    A2 = A - (A - 128) * (0.25 * w)
    out = cv2.cvtColor(np.stack([L2, A2, B2], -1).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return _apply(image, out, mask, sigma=2.0)


def eyes(image: np.ndarray, masks: dict, label_map: np.ndarray, brighten: int = 0,
         bags: int = 0) -> np.ndarray:
    """Brighten the eyes (sclera/iris pop) and soften under-eye bags."""
    import cv2
    out = image
    eye = masks.get("eyes")
    if brighten > 0 and eye is not None and eye.sum() > 20:
        b = brighten / 100.0
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] = np.clip(lab[..., 0] + 22 * b, 0, 255)
        bright = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        out = _apply(out, bright, eye, sigma=1.5)
    if bags > 0 and eye is not None and eye.sum() > 20:
        # under-eye = a band just below the eyes, intersected with skin.
        k = np.ones((5, 25), np.uint8)
        below = cv2.dilate(eye.astype(np.uint8), np.ones((1, 1), np.uint8))
        band = (cv2.dilate(eye.astype(np.uint8), k) > 0) & ~(eye) & (label_map == 1)
        # push the band downward: shift eye mask down and AND with skin
        ys, xs = np.where(eye)
        if len(ys):
            eh = max(4, int((ys.max() - ys.min()) * 0.9))
            shifted = np.zeros_like(eye)
            y2 = np.clip(ys + eh, 0, eye.shape[0] - 1)
            shifted[y2, xs] = True
            band = (cv2.dilate(shifted.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (label_map == 1)
        if band.sum() > 10:
            smooth = cv2.bilateralFilter(out, d=0, sigmaColor=35, sigmaSpace=9)
            out = _apply(out, smooth, band, sigma=4.0 * (bags / 100.0) + 2.0)
    return out


def brighten_face(image: np.ndarray, face_mask: np.ndarray, amount: int = 0) -> np.ndarray:
    """Gently lift the whole face (skin+features), leaving hair/background alone."""
    if amount <= 0 or face_mask is None or face_mask.sum() < 50:
        return image
    import cv2
    a = amount / 100.0
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] + 26 * a, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return _apply(image, out, face_mask, sigma=6.0)

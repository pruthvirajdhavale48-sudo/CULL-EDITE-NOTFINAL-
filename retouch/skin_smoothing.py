"""STEP 6 — skin smoothing (edge-aware frequency separation, texture preserved).

Split the image into a LOW-frequency base (colour/tone) and HIGH-frequency detail (pores/texture)
with an edge-preserving bilateral filter. Smooth ONLY the base to even skin tone; add the detail
back scaled by `texture_preserve` so pores stay visible (never plastic). Applied on the SKIN mask
only — eyes, eyelashes, brows, lips, hair and clothes are untouched.
"""
from __future__ import annotations

import logging

import numpy as np

from .config import RetouchParams

log = logging.getLogger("retouch.skin_smoothing")


def apply(image_rgb: np.ndarray, skin_mask: np.ndarray, params: RetouchParams) -> np.ndarray:
    import cv2
    s = float(np.clip(params.skin_smooth, 0, 1))
    tp = float(np.clip(params.texture_preserve, 0, 1))
    if s <= 0:
        return image_rgb
    skin = skin_mask.astype(bool)
    if skin.sum() < 200:
        return image_rgb

    img = image_rgb.astype(np.float32)
    # LOW = edge-preserving base; HIGH = pore/texture detail.
    low = cv2.bilateralFilter(image_rgb, d=0, sigmaColor=18 + 45 * s,
                              sigmaSpace=7 + 9 * s).astype(np.float32)
    high = img - low
    low_smooth = cv2.GaussianBlur(low, (0, 0), 3 + 7 * s)        # even larger tonal blotches
    low_out = low * (1 - 0.6 * s) + low_smooth * (0.6 * s)
    high_gain = 0.55 + 0.45 * tp                                  # >=0.55 so texture never collapses
    result = np.clip(low_out + high * high_gain, 0, 255)

    if params.shine > 0:
        result = _reduce_shine(result, skin, float(params.shine))

    # confine to skin, feathered
    m = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 3)[..., None]
    return np.clip(img * (1 - m) + result * m, 0, 255).astype(np.uint8)


def _reduce_shine(result: np.ndarray, skin: np.ndarray, amt: float) -> np.ndarray:
    import cv2
    u8 = np.clip(result, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    V, S = hsv[..., 2], hsv[..., 1]
    shine = (V > 205) & (S < 65) & skin
    if shine.sum() < 15:
        return result
    body = skin & (V <= 205)
    v_target = float(np.median(V[body])) if body.any() else 185.0
    hsv[..., 2][shine] = V[shine] * (1 - 0.55 * amt) + v_target * (0.55 * amt)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    feather = cv2.GaussianBlur(shine.astype(np.float32), (0, 0), 3)[..., None]
    return result * (1 - feather) + out * feather

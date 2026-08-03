"""STEP 5 — AI Dodge & Burn (frequency-based tone evening, NO Gaussian blur).

Classic dodge & burn evens the LOW-frequency luminance — lifting harsh shadows and taming small
highlights — while leaving the HIGH-frequency skin texture (pores) untouched. We separate the two
with an EDGE-PRESERVING filter (guided/bilateral, not Gaussian, so there are no halos), pull the
low band toward a locally smoother version, and knock back specular hotspots. Confined to skin.
"""
from __future__ import annotations

import logging

import numpy as np

from .config import RetouchParams

log = logging.getLogger("retouch.dodge_burn")


def apply(image_rgb: np.ndarray, skin_mask: np.ndarray, params: RetouchParams) -> np.ndarray:
    import cv2
    strength = float(np.clip(params.dodge_burn, 0, 1))
    if strength <= 0:
        return image_rgb
    skin = skin_mask.astype(bool)
    if skin.sum() < 200:
        return image_rgb

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]

    # LOW frequency (tone) via an edge-preserving filter — keeps facial edges crisp (no halo).
    low = _edge_preserving(L, radius=max(4, int(0.02 * max(L.shape))))
    high = L - low                                        # texture stays here, untouched
    # a locally smoother tone target: even the uneven transitions / shadow-highlight blotches
    target = _edge_preserving(low, radius=max(8, int(0.05 * max(L.shape))))
    evened = low + (target - low) * (0.7 * strength)      # dodge shadows / burn highlights toward target
    L_out = evened + high

    # tame specular hotspots (small bright highlights) toward the local skin tone
    hot = (L > np.percentile(L[skin], 96)) & skin
    if hot.any():
        L_out[hot] = L_out[hot] * (1 - 0.4 * strength) + float(np.median(L[skin])) * (0.4 * strength)

    lab[..., 0] = np.clip(L_out, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    # confine to skin (feathered) — never touch eyes/lips/hair/clothes
    m = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 3)[..., None]
    return np.clip(image_rgb.astype(np.float32) * (1 - m) + out * m, 0, 255).astype(np.uint8)


def _edge_preserving(x: np.ndarray, radius: int) -> np.ndarray:
    """Edge-aware low-pass. The base is smooth, so it is computed at reduced resolution (<=640px)
    and upsampled — this keeps the (contrib-less) bilateral fallback fast at any input size. Uses
    the guided filter when opencv-contrib is available."""
    import cv2
    xf = x.astype(np.float32)
    h, w = xf.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(xf, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else xf
    r = max(2, int(radius * scale))
    try:
        sm = cv2.ximgproc.guidedFilter(small, small, r, 1e-3)
    except Exception:  # noqa: BLE001
        sm = cv2.bilateralFilter(small, d=0, sigmaColor=12, sigmaSpace=max(3, min(r, 25)))
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1 else sm

"""Algorithmic skin retouch — the fallback that runs when MirrorPPR weights are absent.

This is NOT a substitute *model*; it is classical image processing (the same category as the
OpenCV LaMa fallback and the coarse-mask fallback), so the Retouch button produces real,
texture-preserving results on any machine — including a 17 GB Mac that cannot host a 57 GB
diffusion model. When MirrorPPR weights are dropped in, the adapter prefers MirrorPPR and this
path is not used.

Technique = frequency separation (what retouchers actually do):
  • LOW frequency  (tone/colour) is smoothed  -> evens blotches, redness, under-eye shadow
  • HIGH frequency (pores/texture) is preserved -> skin stays real, never plastic
  • localized spot/blemish/acne removal by inpainting only the small high-deviation blobs
  • specular shine knocked back toward the local skin tone
Everything is confined to the skin mask by the caller; spot/shine detection is also masked here.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("cullandedit.retouch.skinfx")


def retouch_skin(image: np.ndarray, skin_mask: np.ndarray, *, strength: int = 55,
                 texture_preserve: int = 75, shine_reduction: int = 45) -> np.ndarray:
    """image: HxWx3 uint8 RGB. Returns a retouched copy (same shape/dtype). Caller confines the
    result to the skin region; this only reads skin_mask to target spots/shine."""
    import cv2

    s = float(np.clip(strength, 0, 100)) / 100.0
    tp = float(np.clip(texture_preserve, 0, 100)) / 100.0
    if s <= 0:
        return image
    mask = skin_mask.astype(bool)
    img = image.astype(np.float32)

    # --- frequency separation --------------------------------------------- #
    # LOW = edge-preserving base (bilateral keeps facial edges crisp while flattening skin).
    low = cv2.bilateralFilter(image, d=0, sigmaColor=18 + 45 * s,
                              sigmaSpace=7 + 9 * s).astype(np.float32)
    high = img - low                                   # pores / fine texture
    # Flatten larger tonal blotches on the base, then mix by strength.
    low_smooth = cv2.GaussianBlur(low, (0, 0), 3 + 7 * s)
    low_out = low * (1 - 0.65 * s) + low_smooth * (0.65 * s)
    # Keep texture: high-frequency gain follows texture_preserve (>=0.55 so it never goes plastic).
    high_gain = 0.55 + 0.45 * tp
    result = low_out + high * high_gain

    # --- localized blemish / acne / spot removal -------------------------- #
    result = _remove_spots(result, image, mask, s)

    # --- specular shine reduction ----------------------------------------- #
    if shine_reduction > 0:
        result = _reduce_shine(result, mask, float(shine_reduction) / 100.0)

    return np.clip(result, 0, 255).astype(np.uint8)


def _remove_spots(result: np.ndarray, orig: np.ndarray, mask: np.ndarray, s: float) -> np.ndarray:
    """Inpaint only small high-deviation blobs (spots/acne) inside skin — not large soft shadows."""
    import cv2
    if mask.sum() < 50:
        return result
    gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    k = 2 * int(3 + 4 * s) + 1
    med = cv2.medianBlur(gray, k)
    diff = cv2.absdiff(gray, med)                      # local deviation from smooth skin
    thresh = max(6.0, 22.0 - 12.0 * s)                 # more aggressive as strength rises
    spots = ((diff > thresh) & mask).astype(np.uint8)
    # keep compact blemishes; drop thin/edge structures and anything large (shadows, hairlines).
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(spots, connectivity=8)
    keep = np.zeros_like(spots)
    max_area = int(0.0009 * mask.sum()) + 40           # a blemish is small vs the whole face
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= max_area:
            keep[lbl == i] = 1
    if keep.sum() == 0:
        return result
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    radius = 3
    inpainted = cv2.inpaint(np.clip(result, 0, 255).astype(np.uint8), keep, radius,
                            cv2.INPAINT_TELEA).astype(np.float32)
    m = (keep > 0)[..., None]
    return np.where(m, inpainted, result)


def _reduce_shine(result: np.ndarray, mask: np.ndarray, amt: float) -> np.ndarray:
    """Pull bright, low-saturation specular hotspots on skin back toward the local skin tone."""
    import cv2
    u8 = np.clip(result, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    V, S = hsv[..., 2], hsv[..., 1]
    shine = (V > 205) & (S < 65) & mask
    if shine.sum() < 15:
        return result
    body = mask & (V <= 205)
    v_target = float(np.median(V[body])) if body.any() else 185.0
    Vd = V.copy()
    Vd[shine] = V[shine] * (1 - 0.55 * amt) + v_target * (0.55 * amt)
    hsv[..., 2] = Vd
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    feather = cv2.GaussianBlur(shine.astype(np.float32), (0, 0), 3)[..., None]
    return result * (1 - feather) + out * feather

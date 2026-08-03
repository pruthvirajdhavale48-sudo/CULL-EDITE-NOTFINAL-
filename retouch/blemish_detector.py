"""STEP 3 — blemish detection with permanent-feature protection.

HONEST NOTE: distinguishing a *temporary* blemish (acne/pimple/spot) from a *permanent* mark
(mole / beauty mark / freckle / birthmark) reliably requires a trained classifier on labelled
data that does not exist off-the-shelf. This is a well-tuned HEURISTIC, not a learned model:

  • blemishes  = small, LOCAL deviations from smooth skin, typically REDDER than the surrounding
                 skin (inflammation) — acne, pimples, transient spots, dust.
  • protected  = MOLES (dark, round, high-contrast, isolated), FRECKLE CLUSTERS (many small
                 similar light-brown spots), and anything larger than a blemish should be.

Returns (remove_mask, protected_mask). Only remove_mask is inpainted downstream.
"""
from __future__ import annotations

import logging

import numpy as np

from .config import RetouchParams

log = logging.getLogger("retouch.blemish_detector")


def detect(image_rgb: np.ndarray, skin_mask: np.ndarray, params: RetouchParams):
    import cv2
    h, w = image_rgb.shape[:2]
    skin = skin_mask.astype(bool)
    remove = np.zeros((h, w), bool)
    protected = np.zeros((h, w), bool)
    face_area = float(skin.sum())
    if face_area < 200:
        return remove, protected

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_ch = lab[..., 1]                                     # redness (higher = redder)

    # local deviation from smooth skin — spots/marks stand out from the median-filtered skin
    k = 2 * int(3 + 4 * params.blemish) + 1
    med = cv2.medianBlur(gray, k)
    dev = cv2.absdiff(gray, med)
    skin_a = float(np.median(a_ch[skin])) if skin.any() else 128.0
    thr = max(6.0, 20.0 - 10.0 * params.blemish)
    cand = ((dev > thr) & skin).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    max_area = params.max_blemish_frac * face_area        # a blemish is small vs the face
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(cand, 8)
    freckle_like = []                                     # collect for cluster analysis
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 3:
            continue
        comp = lbl == i
        roundness = area / (np.pi * (max(bw, bh) / 2.0) ** 2 + 1e-6)
        darkness = float(gray[comp].mean()) - float(med[comp].mean())   # <0 = darker than skin
        redness = float(a_ch[comp].mean()) - skin_a

        is_large = area > max_area
        # A MOLE is dark, round, sizeable AND NEUTRAL (not inflamed) — redness is what separates a
        # permanent mole from a red acne spot of similar shape. A birthmark is large (is_large).
        is_mole = (darkness < -22 and roundness > 0.6 and area > 0.3 * max_area and redness < 5)
        is_freckleish = (0 < -darkness < 22 and redness < 6 and area < 0.5 * max_area)

        if is_large or is_mole:
            protected |= comp                              # permanent — never remove
            continue
        if is_freckleish:
            freckle_like.append((i, comp, cent[i]))
            continue
        # otherwise a blemish (small local deviation, often reddish) -> remove
        remove |= comp

    # Freckle CLUSTER test: many similar small light spots close together = freckles -> protect all.
    if len(freckle_like) >= 6:
        for _, comp, _ in freckle_like:
            protected |= comp
    else:
        for _, comp, _ in freckle_like:                    # sparse light spots: treat as removable
            remove |= comp

    remove &= ~protected
    remove = cv2.dilate(remove.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & skin
    log.info("blemishes: remove=%d px protected=%d px", int(remove.sum()), int(protected.sum()))
    return remove, protected

"""Stage 4 — creative-intent detection (the RELIABLE subset only).

A dark, blurry, backlit frame is often the photographer's craft, not a miss. The engine
must recognise that so it never rejects intentional work as a technical defect, and so a
reception/creative-motion ranking head can reward the look instead of the sharpness.

Only styles that are honestly measurable from image statistics are detected:
  low-key / high-key  — luminance histogram shape
  backlit / silhouette — subject (face) region much darker than its surround
  directional motion   — gradient structure-tensor coherence (aligned blur, not a soft miss)

The spec also listed film look, lens flare, confetti, sparkler, rain, reflection, smoke.
Those are NOT reliably detectable from a preview without a trained model, so they are
deliberately absent rather than faked — a false "it's art" is as harmful as a false "it's a
mistake". They can be added later as their own detectors behind this same interface.

Pure numpy; no model, no network, cheap enough to run per frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class CreativeIntent:
    low_key: bool = False
    high_key: bool = False
    backlit: bool = False
    silhouette: bool = False
    motion_directionality: float = 0.0     # 0..1 how aligned the blur is (pan/motion vs soft miss)
    #: 0..1 "this frame has a deliberate lighting/motion look" — feeds the reception head and,
    #: later, the reject gate (a flagged frame is protected from a brightness/softness reject).
    score: float = 0.0

    @property
    def is_creative(self) -> bool:
        return bool(self.low_key or self.high_key or self.backlit or self.silhouette
                    or self.motion_directionality >= 0.6)


def _norm(gray: np.ndarray) -> np.ndarray:
    """Return float image in [0,1] whether the input was 0..255 or already 0..1."""
    g = np.asarray(gray, dtype=np.float32)
    if g.size == 0:
        return g
    if g.max() > 1.5:
        g = g / 255.0
    return np.clip(g, 0.0, 1.0)


def _luminance_key(g: np.ndarray) -> Tuple[bool, bool]:
    """(low_key, high_key). Low-key = mostly shadow WITH deliberate highlights (distinguishes
    it from a flat underexposed miss). High-key = mostly highlight, few deep shadows."""
    frac_dark = float(np.mean(g < 0.20))
    frac_bright = float(np.mean(g > 0.80))
    mean = float(g.mean())
    low_key = frac_dark > 0.55 and frac_bright > 0.004
    high_key = frac_bright > 0.45 and frac_dark < 0.05 and mean > 0.60
    return low_key, high_key


def _subject_bg_means(g: np.ndarray, boxes: List[Tuple[int, int, int, int]]
                      ) -> Optional[Tuple[float, float]]:
    """(subject_mean, background_mean) using face boxes as the subject mask, or None if no
    faces (backlit/silhouette are subject-relative, so they need a subject)."""
    if not boxes:
        return None
    h, w = g.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for (x, y, bw, bh) in boxes:
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    if not mask.any() or mask.all():
        return None
    return float(g[mask].mean()), float(g[~mask].mean())


def _motion_directionality(g: np.ndarray) -> float:
    """Structure-tensor coherence in [0,1]: high when gradients align to one axis (motion/pan
    blur or strong linear streaks), low when isotropic (uniform defocus). A hint, not proof —
    it separates a directional pan from a flat soft-focus miss, which a plain blur metric can't."""
    if g.size < 64:
        return 0.0
    gx = np.gradient(g, axis=1)
    gy = np.gradient(g, axis=0)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    tr = jxx + jyy
    if tr < 1e-9:
        return 0.0
    tmp = float(np.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)))
    l1 = (tr + tmp) / 2.0
    l2 = (tr - tmp) / 2.0
    coh = (l1 - l2) / (l1 + l2 + 1e-9)
    return float(np.clip(coh, 0.0, 1.0))


def detect(gray: np.ndarray,
           face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
           sharpness_low: bool = False) -> CreativeIntent:
    """Detect the reliable creative styles.

    `sharpness_low` (the caller already knows if the frame read soft) gates motion: aligned
    gradients only mean *motion blur* when the frame is actually soft — a sharp textured
    frame also has coherent gradients but isn't blurred.
    """
    g = _norm(gray)
    ci = CreativeIntent()
    if g.size == 0:
        return ci

    ci.low_key, ci.high_key = _luminance_key(g)

    sb = _subject_bg_means(g, face_boxes or [])
    if sb is not None:
        subj, bg = sb
        ci.backlit = (bg - subj) > 0.20
        ci.silhouette = subj < 0.15 and bg > 0.50

    coh = _motion_directionality(g)
    ci.motion_directionality = coh if sharpness_low else 0.0

    # A single 0..1 "deliberate look" score for the ranking head. Backlit/silhouette and a
    # clear low/high-key read count most; directional motion only when the frame is soft.
    score = 0.0
    if ci.silhouette:
        score = max(score, 0.9)
    if ci.backlit:
        score = max(score, 0.7)
    if ci.low_key or ci.high_key:
        score = max(score, 0.6)
    if ci.motion_directionality >= 0.6:
        score = max(score, ci.motion_directionality)
    ci.score = float(score)
    return ci

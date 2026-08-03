"""STEP 7 — automatic quality control.

Measures the retouched result against the original ON THE SKIN, and if it looks over-processed
(texture lost / plastic / halo / blur / colour shift) it automatically blends back toward the
original until the result is natural again. This is what keeps the engine from ever producing
plastic skin regardless of the chosen strength.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("retouch.quality")


@dataclass
class QualityReport:
    texture_ratio: float     # retained high-freq energy vs original (1 = identical, <0.5 = plastic)
    color_shift: float       # mean Lab a/b shift on skin
    halo: float              # low-freq overshoot at the skin boundary
    ok: bool


def _hf_energy(img: np.ndarray, mask: np.ndarray) -> float:
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf = g - cv2.GaussianBlur(g, (0, 0), 2)
    return float(hf[mask].std()) if mask.any() else 0.0


def measure(original: np.ndarray, retouched: np.ndarray, skin_mask: np.ndarray) -> QualityReport:
    import cv2
    skin = skin_mask.astype(bool)
    if skin.sum() < 200:
        return QualityReport(1.0, 0.0, 0.0, True)
    to = _hf_energy(original, skin)
    tr = _hf_energy(retouched, skin)
    texture_ratio = float(tr / (to + 1e-6))

    lo = cv2.cvtColor(original, cv2.COLOR_RGB2LAB).astype(np.float32)
    lr = cv2.cvtColor(retouched, cv2.COLOR_RGB2LAB).astype(np.float32)
    color_shift = float(np.abs(lo[..., 1:][skin] - lr[..., 1:][skin]).mean())

    # halo: low-freq of the difference, sampled in a band around the skin edge
    diff = cv2.cvtColor(retouched, cv2.COLOR_RGB2GRAY).astype(np.float32) - \
        cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low = cv2.GaussianBlur(diff, (0, 0), 6)
    edge = (cv2.dilate(skin.astype(np.uint8), np.ones((9, 9), np.uint8)) -
            cv2.erode(skin.astype(np.uint8), np.ones((9, 9), np.uint8))).astype(bool)
    halo = float(np.abs(low[edge]).mean()) if edge.any() else 0.0

    ok = texture_ratio >= 0.55 and color_shift <= 8.0 and halo <= 6.0
    return QualityReport(texture_ratio, color_shift, halo, ok)


def auto_reduce(original: np.ndarray, retouched: np.ndarray, skin_mask: np.ndarray,
                max_steps: int = 4):
    """If the retouch fails QC, blend back toward the original (lower effective strength) until it
    passes. Returns (result, applied_factor, report)."""
    factor = 1.0
    result = retouched
    report = measure(original, result, skin_mask)
    steps = 0
    while not report.ok and steps < max_steps:
        factor *= 0.65
        result = np.clip(original.astype(np.float32) * (1 - factor)
                         + retouched.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        report = measure(original, result, skin_mask)
        steps += 1
    if not report.ok:
        result = original                                  # give up gracefully rather than ship plastic
        factor = 0.0
    log.info("QC: texture=%.2f color=%.2f halo=%.2f ok=%s factor=%.2f",
             report.texture_ratio, report.color_shift, report.halo, report.ok, factor)
    return result, factor, report

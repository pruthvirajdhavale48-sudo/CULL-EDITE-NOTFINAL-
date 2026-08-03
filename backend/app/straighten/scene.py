"""Scene classification — decides WHICH cues to trust for a given photo.

A portrait has no architecture, so lines must not drive it. A cathedral interior has
no reliable eye line, so faces must not drive it. Getting this split right matters
more than any single estimator.

This uses cheap, explainable signals already computed by the pipeline (face count and
size, the mix of horizontal/vertical structure, sky presence). A learned classifier
(DINOv2) can be dropped in behind `classify()` without touching any caller — but at
~100 ms/image it would add over an hour to a 5,000-image gallery, and the geometry
here is strong enough that it isn't worth that trade today.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .settings import (ARCHITECTURE, COUPLE, GROUP, INDOOR, LANDSCAPE, OUTDOOR,
                       PORTRAIT, UNKNOWN)

# A face this big means the person IS the subject.
PORTRAIT_FACE_FRAC = 0.012
# This much structural line length means the frame is carried by architecture.
ARCH_LINE_DENSITY = 0.55
SKY_ROW_FRAC = 0.35          # top third of the frame
SKY_BRIGHT = 0.62


def _sky_fraction(gray: np.ndarray) -> float:
    """How much of the upper frame is bright, low-texture sky."""
    h = gray.shape[0]
    top = gray[: int(h * SKY_ROW_FRAC)].astype(np.float32) / 255.0
    if top.size == 0:
        return 0.0
    bright = top > SKY_BRIGHT
    # Sky is smooth: reject bright-but-busy regions (a lit ceiling with beams).
    gy, gx = np.gradient(top)
    smooth = (np.hypot(gx, gy) < 0.06)
    return float((bright & smooth).mean())


def classify(gray: np.ndarray, faces: List, segments: Optional[np.ndarray] = None,
             line_conf: float = 0.0) -> str:
    """Best-guess scene type from the signals we already have."""
    H, W = gray.shape[:2]
    n_faces = len(faces)
    biggest = max((f.area_frac for f in faces), default=0.0)

    # Structural line density: total reference-line length / image diagonal.
    density = 0.0
    if segments is not None and len(segments):
        d = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        diag = math.hypot(W, H)
        density = float(d.sum() / (diag * 8.0))     # 8 diagonals of line = "dense"

    sky = _sky_fraction(gray)

    # People dominate the frame → portrait family, regardless of what's behind them.
    if biggest >= PORTRAIT_FACE_FRAC:
        if n_faces >= 4:
            return GROUP
        if n_faces == 2:
            return COUPLE
        return PORTRAIT

    # Big open sky and few strong verticals → landscape (horizon is the cue).
    if sky > 0.30 and density < ARCH_LINE_DENSITY:
        return LANDSCAPE

    # Lots of confident structure → architecture.
    if density >= ARCH_LINE_DENSITY and line_conf > 0.5:
        return ARCHITECTURE

    if n_faces >= 4:
        return GROUP
    if n_faces:
        # Small faces amongst structure: a ceremony wide shot.
        return OUTDOOR if sky > 0.15 else INDOOR
    return OUTDOOR if sky > 0.15 else (INDOOR if density > 0.25 else UNKNOWN)

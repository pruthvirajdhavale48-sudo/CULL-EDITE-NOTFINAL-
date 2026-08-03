"""Stage 4 — creative-intent detection on synthetic images (no model, no inference).

The point of this stage: a dark/backlit/blurry frame is often craft, not a defect. These
pin that the RELIABLE styles are detected from image stats, and that motion is only called
when the frame is actually soft (a sharp textured frame also has coherent gradients).
"""
from __future__ import annotations

import numpy as np

from app.culling.creative_intent import CreativeIntent, detect


def _img(fill, size=128):
    return np.full((size, size), fill, dtype=np.float32)


def test_high_key_bright_low_contrast():
    ci = detect(_img(0.9))
    assert ci.high_key and not ci.low_key
    assert ci.score > 0.0


def test_low_key_dark_with_a_highlight():
    g = _img(0.05)
    g[10:20, 10:20] = 0.95            # a deliberate bright accent
    ci = detect(g)
    assert ci.low_key and not ci.high_key


def test_flat_underexposed_is_not_low_key():
    """No highlights at all => a miss, not low-key art. Must NOT be flagged creative."""
    ci = detect(_img(0.05))
    assert not ci.low_key


def test_silhouette_dark_subject_bright_background():
    g = _img(0.85)                     # bright background
    g[40:90, 40:90] = 0.05             # near-black subject
    ci = detect(g, face_boxes=[(40, 40, 50, 50)])
    assert ci.silhouette and ci.backlit
    assert ci.score >= 0.9


def test_backlit_without_full_silhouette():
    g = _img(0.75)
    g[40:90, 40:90] = 0.40             # subject darker than bg, but not black
    ci = detect(g, face_boxes=[(40, 40, 50, 50)])
    assert ci.backlit and not ci.silhouette


def test_motion_only_counts_when_soft():
    """Directional gradients (horizontal streaks) read as motion ONLY when the caller says
    the frame is soft — a sharp textured frame is not motion blur."""
    g = np.tile(np.linspace(0, 1, 128, dtype=np.float32), (128, 1))  # strong horizontal gradient
    sharp = detect(g, sharpness_low=False)
    soft = detect(g, sharpness_low=True)
    assert sharp.motion_directionality == 0.0
    assert soft.motion_directionality > 0.0


def test_accepts_0_255_or_0_1_range():
    a = detect(_img(0.9))
    b = detect((_img(0.9) * 255).astype(np.uint8))
    assert a.high_key == b.high_key


def test_empty_is_safe():
    ci = detect(np.zeros((0, 0), dtype=np.float32))
    assert isinstance(ci, CreativeIntent) and ci.score == 0.0

"""Exposure normalises BOTH ways: lift dark frames, bring over-bright frames DOWN.

Darkening used to be near-disabled (-0.35 clamp + 0.4 bias) so over-exposed originals stayed
bright while dark ones got corrected — an inconsistent gallery. These pin that a clearly
bright frame now gets a real negative EV and a dark frame a positive one.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.wb.resolver import _auto_exposure, _EXPO_DARKEN_MAX, _EXPO_BRIGHTEN_MAX


def _img(tmp_path, name, level):
    p = tmp_path / f"{name}.jpg"
    arr = np.full((128, 128, 3), int(level * 255), dtype=np.uint8)
    Image.fromarray(arr).save(p)
    return str(p)


def test_bright_frame_is_darkened(tmp_path):
    ev = _auto_exposure(_img(tmp_path, "bright", 0.75))
    assert ev < -0.15, "an over-bright frame must get a real negative EV, not ~0"
    assert ev >= _EXPO_DARKEN_MAX - 1e-6


def test_dark_frame_is_brightened(tmp_path):
    ev = _auto_exposure(_img(tmp_path, "dark", 0.18))
    assert ev > 0.2
    assert ev <= _EXPO_BRIGHTEN_MAX + 1e-6


def test_well_exposed_frame_is_left_alone(tmp_path):
    # median ~0.45 target -> inside the soft dead zone -> ~no correction.
    ev = _auto_exposure(_img(tmp_path, "ok", 0.45))
    assert abs(ev) < 0.1


def test_darkening_is_now_meaningfully_below_the_old_cap(tmp_path):
    """The old behaviour capped darkening at -0.35; a very bright frame must now be able to
    exceed that."""
    ev = _auto_exposure(_img(tmp_path, "verybright", 0.88))
    assert ev < -0.35

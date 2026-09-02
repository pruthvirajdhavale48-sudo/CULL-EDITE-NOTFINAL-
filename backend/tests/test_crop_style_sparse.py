"""`_read_catalog_crops` must read Lightroom's SPARSE crop keys correctly.

Lightroom writes a crop side only when it departs from the full frame, so a
one-axis crop names two sides and omits the other two. Requiring all four
discarded 1,187 of 4,328 real crops (27%) — and non-randomly, since the frames
dropped were exactly the pure aspect-ratio changes.
"""
from __future__ import annotations

import sqlite3

import pytest

from app.training.crop_style import _read_catalog_crops


def _catalog(tmp_path, blobs):
    p = tmp_path / "t.lrcat"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE Adobe_imageDevelopSettings (text TEXT)")
    con.executemany("INSERT INTO Adobe_imageDevelopSettings VALUES (?)", [(b,) for b in blobs])
    con.commit()
    con.close()
    return str(p)


def test_single_axis_crop_is_counted(tmp_path):
    """The regression: only Top and Bottom are named, Left/Right are at identity."""
    _, keeps, _ = _read_catalog_crops(_catalog(tmp_path, ["CropBottom = 0.9, CropTop = 0.1"]))
    assert keeps == pytest.approx([0.8])          # (0.9-0.1) * (1-0) — was dropped entirely


def test_all_four_sides_still_counted(tmp_path):
    _, keeps, _ = _read_catalog_crops(_catalog(
        tmp_path, ["CropTop = 0.1, CropLeft = 0.1, CropBottom = 0.9, CropRight = 0.9"]))
    assert keeps == pytest.approx([0.64])


def test_explicit_zero_side_is_not_read_as_absent(tmp_path):
    """The `0.0`-falsy trap, pinned.

    A frame cropped from the bottom only, with `CropTop = 0` written out
    explicitly. Any presence test using truthiness rather than `is not None`
    reads that zero as "absent". Here it makes no difference to the AREA (0 is
    also the identity), so the test asserts the frame is COUNTED at all — which
    is what a truthiness bug would break if it required every side.
    """
    _, keeps, _ = _read_catalog_crops(_catalog(
        tmp_path, ["CropTop = 0, CropLeft = 0, CropBottom = 0.75, CropRight = 1"]))
    assert keeps == pytest.approx([0.75])


def test_uncropped_frame_contributes_nothing(tmp_path):
    """No crop key at all: not cropped, and not a keep=1.0 sample either — it must
    not enter the denominator."""
    _, keeps, total = _read_catalog_crops(_catalog(tmp_path, ["Exposure2012 = 0.4"]))
    assert keeps == [] and total == 1


def test_degenerate_rect_is_rejected(tmp_path):
    """Inverted/zero-area rects are not crops."""
    _, keeps, _ = _read_catalog_crops(_catalog(tmp_path, ["CropTop = 0.9, CropBottom = 0.1"]))
    assert keeps == []


def test_angles_are_read_independently_of_the_rect(tmp_path):
    angles, keeps, _ = _read_catalog_crops(_catalog(tmp_path, ["CropAngle = 0.78"]))
    assert angles == pytest.approx([0.78]) and keeps == []

"""Crop rules: keep the photo AS SHOT, then straighten.

The photographer's rule. A straightened photo must come back with its original framing —
the only thing removed is the sliver of corner the rotation itself exposes. No recompose,
no zoom, no ratio change unless one was explicitly asked for.
"""
from __future__ import annotations

import re

import pytest

from app.delivery.catalog_write import develop_lua
from app.ingest.job_model import Frame
from app.straighten import inscribed_crop


def _crop_keys(lua: str) -> dict:
    return dict(re.findall(r'(Crop\w+|HasCrop) = ([\d.\-a-z]+)', lua))


def _area(k: dict) -> float:
    return ((float(k["CropBottom"]) - float(k["CropTop"]))
            * (float(k["CropRight"]) - float(k["CropLeft"])))


def test_straightening_keeps_the_as_shot_frame():
    """Only the corner the rotation exposes is trimmed — a 2 deg correction keeps ~90%."""
    f = Frame(raw_path="x.CR3", basename="X", orientation=1)
    f.layer3 = {"crop": inscribed_crop(-2.0, aspect=1.5)}

    k = _crop_keys(develop_lua(f, None, None, None))
    assert k["HasCrop"] == "true"
    assert float(k["CropAngle"]) == pytest.approx(-2.0)
    assert 0.85 < _area(k) < 0.97, f"a 2 deg straighten should barely crop; kept {_area(k):.0%}"

    # Centred: the framing is not shifted, only shrunk.
    assert float(k["CropTop"]) == pytest.approx(1 - float(k["CropBottom"]), abs=1e-4)
    assert float(k["CropLeft"]) == pytest.approx(1 - float(k["CropRight"]), abs=1e-4)


def test_an_existing_crop_is_reset_to_as_shot_before_straightening():
    """A photo already cropped tight (by the photographer, or by Aftershoot) goes back to
    its full as-shot frame and is then straightened — not straightened INSIDE the old crop.
    """
    base = ('s = {\nCropTop = 0.15, CropLeft = 0.20, CropBottom = 0.85, CropRight = 0.80,\n'
            'CropAngle = 0, HasCrop = true, ProcessVersion = "15.4",\n}')
    f = Frame(raw_path="x.CR3", basename="X", orientation=1)
    f.layer3 = {"crop": inscribed_crop(-2.0, aspect=1.5)}

    k = _crop_keys(develop_lua(f, None, None, None, base_text=base))
    assert _area(k) > 0.85, (
        f"stayed inside the old 42% crop instead of returning to the as-shot frame "
        f"(kept {_area(k):.0%})")


def test_no_rotation_means_no_crop_at_all():
    """A photo we didn't straighten keeps every pixel it was shot with."""
    assert inscribed_crop(0.0) is None

    f = Frame(raw_path="x.CR3", basename="X", orientation=1)
    lua = develop_lua(f, None, None, None)
    assert "HasCrop" not in lua
    assert "CropAngle" not in lua


def test_a_bigger_rotation_costs_more_frame_but_stays_centred():
    small = _crop_keys(develop_lua(_frame(-1.0), None, None, None))
    big = _crop_keys(develop_lua(_frame(-8.0), None, None, None))
    assert _area(small) > _area(big), "a bigger rotation must trim more"
    assert _area(big) > 0.6, "an 8 deg straighten should not eat half the photo"


def _frame(angle: float) -> Frame:
    f = Frame(raw_path="x.CR3", basename="X", orientation=1)
    f.layer3 = {"crop": inscribed_crop(angle, aspect=1.5)}
    return f


def test_previews_are_upright_so_the_crop_is_never_rotated_twice():
    """Previews are stood upright at extraction, so `orientation` is always 1 and the crop
    we measure on a preview is already in Lightroom's display space.

    If a RAW's 6/8 tag were passed through here, orient_crop would rotate the crop a SECOND
    time and hand Lightroom a sideways frame.
    """
    from app.delivery.xmp import orient_crop

    crop = {"top": 0.02, "left": 0.05, "bottom": 0.98, "right": 0.95, "angle": -2.0}
    assert orient_crop(crop, 1) == crop           # identity, as it must be

    # ...and the sanity check that it would NOT be, if orientation leaked through.
    assert orient_crop(crop, 6) != crop

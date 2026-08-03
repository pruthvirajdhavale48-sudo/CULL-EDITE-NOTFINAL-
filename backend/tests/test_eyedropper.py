"""Automatic Lightroom eyedropper — the safety properties.

This engine sits IN FRONT of the existing WB stack and must be incapable of making it
worse: if it cannot find a neutral it trusts, it returns None and everything downstream
behaves exactly as it did before.

The two traps it exists to avoid, both measured before the module was written:
  * the embedded JPEG cannot be used — a camera renders its own white AS white, so both
    bodies' preview-whites agreed to 1% while their metadata differed by 822 K;
  * "the brightest region" is the SKY, not the dress — sampling it read 7186 K on the R5
    (camera said 5833 K) and WIDENED the body gap to 1304 K.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.wb import eyedropper as E


def _png(tmp_path, arr, name="p.jpg"):
    from PIL import Image
    p = tmp_path / name
    Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).save(p, quality=97)
    return str(p)


def _scene(sky=True, neutral_patch=True, sat=0.0):
    """A crude outdoor frame: bright sky on top, mid ground, optional neutral object."""
    rng = np.random.default_rng(0)
    h, w = 300, 400
    img = np.zeros((h, w, 3), np.float32)
    img[:, :] = (60, 70, 55)                       # dark green-ish ground
    if sky:
        img[: int(h * 0.28), :] = (205, 220, 245)  # bright BLUE sky — the false neutral
    if neutral_patch:
        base = np.array([190.0, 190.0, 190.0])
        base[0] *= (1.0 + sat)                     # push it off-neutral on demand
        base[2] *= (1.0 - sat)
        img[170:250, 150:280] = base               # a white object, low in the frame
    img += rng.normal(0, 1.5, img.shape)
    return img


# --- what it refuses ------------------------------------------------------------
def test_the_sky_is_never_used_as_the_neutral(tmp_path):
    """The failure that motivated the module: outdoors the sky is the brightest thing in
    frame, and it is a 7000K+ light SOURCE, not a neutral object lit by it."""
    p = _png(tmp_path, _scene(sky=True, neutral_patch=False))
    assert E.find_patch(p) is None, "a frame whose only bright neutral-ish area is sky " \
                                    "must yield NO patch"


def test_a_neutral_below_the_sky_is_found(tmp_path):
    p = _png(tmp_path, _scene(sky=True, neutral_patch=True))
    got = E.find_patch(p)
    assert got is not None
    # ...and it must be the OBJECT, not the sky band at the top.
    assert got["box"][1] > E.SKY_TOP_FRAC, f"patch came from the sky region: {got['box']}"


def test_a_coloured_object_is_not_treated_as_neutral(tmp_path):
    """A red lehenga is bright and large — and it is not grey."""
    p = _png(tmp_path, _scene(sky=False, neutral_patch=True, sat=0.35))
    got = E.find_patch(p)
    assert got is None or got["sat"] < E.MAX_SAT


def test_skin_is_excluded(tmp_path):
    """Skin is the perfect false neutral: low-saturation, bright, and everywhere at a
    wedding."""
    rng = np.random.default_rng(1)
    img = np.full((300, 400, 3), 40.0, np.float32)
    img[120:260, 120:300] = (215, 170, 145)        # a big skin-toned area
    img += rng.normal(0, 1.0, img.shape)
    assert E.find_patch(_png(tmp_path, img)) is None


# --- degrading safely -----------------------------------------------------------
def test_a_missing_raw_returns_none_not_an_exception():
    assert E.eyedrop("/no/such.CR3", "/no/such.jpg") is None


def test_an_unreadable_preview_returns_none(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not a jpeg")
    assert E.find_patch(str(bad)) is None


def test_a_flat_frame_with_nothing_neutral_returns_none(tmp_path):
    """No neutral -> defer to the existing AI. This is the spec's fallback rule and the
    reason the engine can never make WB worse."""
    rng = np.random.default_rng(2)
    img = np.full((300, 400, 3), 30.0, np.float32) + rng.normal(0, 2, (300, 400, 3))
    assert E.find_patch(_png(tmp_path, img)) is None


# --- confidence -----------------------------------------------------------------
def test_confidence_prefers_a_neutral_on_the_subject():
    """A white shirt is lit by the same light as the face; a neutral loose in the scene
    may not be."""
    base = {"sat": 0.02, "px": 4000, "spread": 0.02}
    on_subject = E._confidence({**base, "source": "subject"})
    in_scene = E._confidence({**base, "source": "scene"})
    assert on_subject > in_scene


def test_confidence_falls_as_the_patch_gets_less_neutral():
    a = E._confidence({"sat": 0.01, "px": 4000, "spread": 0.02, "source": "scene"})
    b = E._confidence({"sat": 0.09, "px": 4000, "spread": 0.02, "source": "scene"})
    assert a > b


def test_a_busy_patch_scores_below_a_flat_one():
    """A patch spanning several objects averages them into a colour that is nothing."""
    flat = E._confidence({"sat": 0.02, "px": 4000, "spread": 0.01, "source": "scene"})
    busy = E._confidence({"sat": 0.02, "px": 4000, "spread": 0.30, "source": "scene"})
    assert flat > busy


def test_the_engine_is_off_by_default():
    """It costs a Bayer read (1.11s on 45MP) and is not yet proven better than the
    metadata anchor — so it must not silently join every import."""
    from app.ingest import service
    assert service.EYEDROPPER is False

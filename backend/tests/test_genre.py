"""Shoot genre — declared by the photographer, not guessed.

The failure this fixes is total, not marginal: the gate is `frac_black < 0.45` and a real
night sky measures 97.9% black, a concert 72.5%. Every astro frame and most concert
frames were HARD REJECTED as "Exposure destroyed" before any scoring ran.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.culling import genre as G
from app.culling.detectors import _exposure_ok, _tone_quality
from app.culling.options import CullOptions


def _night_sky():
    rng = np.random.default_rng(0)
    g = np.abs(rng.normal(1.5, 1.2, (256, 256)))
    for _ in range(200):                       # stars
        y, x = rng.integers(0, 256, 2)
        g[y, x] = rng.uniform(170, 255)
    return g.clip(0, 255).astype(np.float32)


def _concert():
    rng = np.random.default_rng(1)
    g = np.abs(rng.normal(2.5, 2.0, (256, 256)))
    g[90:150, 95:165] = rng.normal(140, 45, (60, 70)).clip(0, 255)   # spotlit performer
    return g.clip(0, 255).astype(np.float32)


# --- the gate -------------------------------------------------------------------
def test_a_night_sky_is_not_a_misfire_even_at_a_wedding():
    """This assertion used to be inverted: the gate counted clipped pixels, so a 98%-black
    frame failed at a wedding. Measured on a real 5,715-frame wedding, that rule binned 374
    good photos — a moody restaurant interior (67% black), group shots against an overcast
    sky, snow. Darkness is not damage. A frame is only destroyed when nothing in it carries
    detail, which a star field does."""
    sky = _night_sky()
    assert float((sky < 4).mean()) > 0.9, "fixture must really be a night sky"
    assert _exposure_ok(sky, G.get("wedding")) is True


def test_the_same_night_sky_survives_under_astro():
    assert _exposure_ok(_night_sky(), G.get("astro")) is True


def test_a_spotlit_performer_survives_under_every_genre():
    """A lit subject in a black room is a photograph, not a misfire — under any genre."""
    c = _concert()
    assert _exposure_ok(c, G.get("wedding")) is True
    assert _exposure_ok(c, G.get("concert")) is True


def test_astro_still_rejects_a_truly_empty_frame():
    """The gate must not become a no-op — a lens-cap frame is still a misfire."""
    black = np.zeros((256, 256), np.float32)
    assert _exposure_ok(black, G.get("astro")) is False


def test_blown_windows_are_tolerated_at_a_wedding_too():
    """THE regression. Kitty's 50th 7F6A2250 is exactly this frame — a venue interior with
    blown windows — and the old wedding gate called it "Exposure destroyed" and binned it.
    Weddings happen indoors next to windows; this must never fail again."""
    rng = np.random.default_rng(2)
    room = rng.normal(110, 30, (256, 256)).clip(0, 255).astype(np.float32)
    room[:, :120] = 255.0                       # ~47% of the frame is a blown window
    assert _exposure_ok(room, G.get("wedding")) is True
    assert _exposure_ok(room, G.get("real_estate")) is True


def test_the_gate_still_rejects_frames_with_no_picture_in_them():
    """The gate must not become a no-op. These are the only 5 frames it rejected across
    the real 5,715-frame shoot: black misfires and one total whiteout."""
    black = np.zeros((256, 256), np.float32)
    white = np.full((256, 256), 255.0, np.float32)
    for genre in ("wedding", "astro", "night", "concert"):
        assert _exposure_ok(black, G.get(genre)) is False, genre
        assert _exposure_ok(white, G.get(genre)) is False, genre


# --- tone -----------------------------------------------------------------------
def test_dark_scene_tone_is_not_zeroed_by_darkness():
    """`(1 - crushed*4)` zeroes at 25% crushed, and tone is 0.26 of a no-face frame's
    aesthetic — so a night frame that passed the gate still ranked last in its shoot."""
    sky = _night_sky()
    assert _tone_quality(sky, G.get("wedding")) == pytest.approx(0.0, abs=1e-6)
    assert _tone_quality(sky, G.get("astro")) > 0.2


def test_dark_scene_tone_still_separates_good_from_murk():
    """It must not become "everything dark is fine": a uniformly murky frame with no
    lit detail must still score below a sky with real stars."""
    rng = np.random.default_rng(3)
    murk = np.abs(rng.normal(6, 1.0, (256, 256))).clip(0, 255).astype(np.float32)
    assert _tone_quality(murk, G.get("astro")) < _tone_quality(_night_sky(), G.get("astro"))


# --- profile plumbing -----------------------------------------------------------
def test_options_resolve_the_declared_genre():
    assert CullOptions.from_dict({"genre": "astro"}).profile.key == "astro"
    assert CullOptions.from_dict({"genre": "Real Estate"}).profile.key == "real_estate"


def test_an_unknown_genre_falls_back_to_wedding_and_never_raises():
    """An older client, or a saved job from before this existed, must still cull."""
    assert CullOptions.from_dict({"genre": "underwater-basketweaving"}).profile.key == "wedding"
    assert CullOptions.from_dict({}).profile.key == "wedding"
    assert G.get(None).key == "wedding"


def test_every_requested_genre_exists():
    for k in ("portrait", "landscape", "architecture", "wedding", "fashion", "sports",
              "wildlife", "macro", "food", "product", "street", "travel", "night",
              "astro", "real_estate", "drone", "event", "concert", "documentary"):
        assert k in G.PROFILES, k
    assert len(G.choices()) == 19


def test_genres_without_human_subjects_never_judge_eyes():
    """There are no eyes to judge on a building, and an animal's blink is not a
    bride's — a false blink costs a keeper."""
    for k in ("landscape", "architecture", "wildlife", "macro", "food", "product",
              "astro", "drone"):
        assert G.get(k).judge_eyes is False, k
        assert G.get(k).expect_faces is False, k
    assert G.get("wedding").judge_eyes is True

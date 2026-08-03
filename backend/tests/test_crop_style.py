"""Crop & Straightening training learns PREFERENCES, not geometry.

MEASURED first (see crop_style.py): a ridge on the 48 image features cannot predict crop
geometry — every crop target scored at or worse than predicting the mean, because those
features are colour statistics. So this trains the tolerances the geometric engines in
app/straighten/ and app/crop/ are parameterised by.
"""
import json
import sqlite3

import numpy as np
import pytest

from app.crop.settings import CropSettings
from app.straighten.settings import StraightenSettings
from app.training import crop_style as CS


def _catalog(tmp_path, entries):
    """A catalog whose develop text carries crop keys, the way Lightroom writes them.

    `keep` is the LINEAR fraction of each side kept, so the resulting AREA is keep**2 —
    which is exactly the conversion `learn_from_catalogs` has to undo (the crop engine's
    zoom is linear, Lightroom's rect is not).
    """
    # Unique per call — a test that builds TWO catalogs (e.g. re-training one half) would
    # otherwise collide on the same file.
    p = tmp_path / f"c{len(list(tmp_path.glob('*.lrcat')))}.lrcat"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE Adobe_imageDevelopSettings (id_local INTEGER, text TEXT)")
    for i, (angle, keep) in enumerate(entries):
        if angle is None and keep is None:
            txt = "s = {\n\tExposure2012 = 0.5,\n}"     # uncropped: NO crop keys at all
        else:
            side = (1.0 - (keep or 1.0)) / 2.0
            txt = ("s = {\n"
                   f"\tCropAngle = {angle if angle is not None else 0.0},\n"
                   f"\tCropTop = {side},\n\tCropLeft = {side},\n"
                   f"\tCropBottom = {1 - side},\n\tCropRight = {1 - side},\n}}")
        con.execute("INSERT INTO Adobe_imageDevelopSettings VALUES (?,?)", (i, txt))
    con.commit()
    con.close()
    return str(p)


def test_learns_the_habit_from_a_catalog(tmp_path):
    # 300 photos rotated ~1 deg, each side cropped to 0.9 -> 0.81 of the AREA
    cat = _catalog(tmp_path, [(1.0, 0.9)] * 300)
    st = CS.learn_from_catalogs([cat])
    assert st.usable and st.n_with_crop == 300
    assert st.straighten_rate == pytest.approx(1.0)
    assert st.median_abs_angle == pytest.approx(1.0, abs=0.01)
    # stored as AREA (0.9 * 0.9), exposed to the engine as LINEAR (0.9)
    assert st.median_keep == pytest.approx(0.81, abs=0.01)
    assert st.zoom_min == pytest.approx(0.9, abs=0.02)


def test_an_uncropped_catalog_yields_no_style(tmp_path):
    """Lightroom OMITS crop keys entirely when a photo is uncropped — measured: 0 of 400
    develop texts in kishor carry any. So absence must read as 'never cropped', and the
    engines must keep their defaults rather than adopt a fabricated habit."""
    cat = _catalog(tmp_path, [(None, None)] * 300)
    st = CS.learn_from_catalogs([cat])
    assert st.n_with_crop == 0 and not st.usable
    s = StraightenSettings()
    before = s.min_rotation
    assert CS.apply_to_settings(s, CropSettings(), st) == {}
    assert s.min_rotation == before, "defaults were overwritten from no evidence"


def test_too_few_samples_is_refused(tmp_path):
    """A habit measured from a handful of frames is not a habit."""
    cat = _catalog(tmp_path, [(2.0, 0.5)] * (CS.MIN_SAMPLES - 1))
    assert not CS.learn_from_catalogs([cat]).usable


def test_an_outlier_rotation_cannot_widen_the_limit(tmp_path):
    """p99, not max: one 40-degree mistake must not licence 40-degree rotations."""
    cat = _catalog(tmp_path, [(1.0, 0.9)] * 300 + [(40.0, 0.9)])
    st = CS.learn_from_catalogs([cat])
    assert st.max_rotation is not None and st.max_rotation < 5.0


def test_applied_values_are_clamped_to_sane_bands(tmp_path):
    """A learned value is a preference, not a licence to set a nonsense limit."""
    cat = _catalog(tmp_path, [(0.001, 0.01)] * 300)      # absurd: no rotation, 1% crop
    st = CS.learn_from_catalogs([cat])
    ss, cs = StraightenSettings(), CropSettings()
    CS.apply_to_settings(ss, cs, st)
    assert 0.1 <= ss.min_rotation <= 2.0
    assert 0.50 <= cs.zoom_min <= 0.98, "a single hard crop must not licence it everywhere"


def test_round_trips_and_degrades_safely(tmp_path):
    cat = _catalog(tmp_path, [(1.5, 0.8)] * 300)
    st = CS.learn_from_catalogs([cat])
    p = tmp_path / "nested" / "crop_style.json"
    CS.save(st, p)
    assert CS.load(p).median_abs_angle == pytest.approx(st.median_abs_angle)
    assert CS.load(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert CS.load(bad) is None


def test_cropping_and_straightening_are_SEPARATE_aspects():
    """Two controls, not one: a photographer may trust their straightening and not their
    cropping, and must be able to train either alone."""
    from app.training.admin_train import ASPECTS, aspect_choices
    assert "crop" in ASPECTS and "straighten" in ASPECTS
    labels = {c["key"]: c["label"] for c in aspect_choices()}
    assert labels["crop"] == "Cropping"
    assert labels["straighten"] == "Straightening"


def test_neither_claims_slider_targets():
    """Neither may claim slider columns — that would let them overwrite tone weights."""
    from app.training.admin_train import aspect_targets
    assert aspect_targets(["crop"]) == []
    assert aspect_targets(["straighten"]) == []


def test_training_one_half_does_not_blank_the_other(tmp_path, monkeypatch):
    """THE contract for a split control, and the same one the slider aspects have:
    'unticked aspects keep exactly what they had'."""
    monkeypatch.setattr(CS, "STYLE_PATH", tmp_path / "style.json")
    both = _catalog(tmp_path, [(2.0, 0.8)] * 300)
    full = CS.learn_from_catalogs([both])
    CS.save(full, CS.STYLE_PATH)
    assert full.has_straighten and full.has_crop

    # Re-train ONLY straightening, from a catalog with a different angle habit.
    other = _catalog(tmp_path, [(1.0, 0.8)] * 300)
    only_str = CS.learn_from_catalogs([other], parts={"straighten"},
                                      previous=full)
    assert only_str.has_straighten and only_str.has_crop, "the crop half was dropped"
    assert only_str.zoom_min == pytest.approx(full.zoom_min), "crop habit was overwritten"
    assert only_str.median_abs_angle == pytest.approx(1.0, abs=0.05), "straighten not relearned"


def test_a_half_that_was_never_trained_is_not_applied(tmp_path):
    """A style carrying only straightening must not touch the crop engine."""
    cat = _catalog(tmp_path, [(2.0, 0.8)] * 300)
    st = CS.learn_from_catalogs([cat], parts={"straighten"}, previous=CS.CropStyle())
    assert st.has_straighten and not st.has_crop
    cs = CropSettings()
    before = cs.zoom_min
    CS.apply_to_settings(StraightenSettings(), cs, st)
    assert cs.zoom_min == before, "crop settings changed from an untrained half"


def test_explicit_settings_are_never_overridden():
    """The learned style applies only when the caller passed NO settings; an explicit
    object is the user's own choice."""
    import inspect
    from app import straighten
    src = inspect.getsource(straighten)
    assert "settings if settings is not None else _with_learned_style(" in src


# --- the LINK: trained style must reach the Edit path ----------------------------
def test_delivery_applies_the_learned_style():
    """The Edit panel builds settings via `from_dict`, i.e. EXPLICIT objects — which
    bypasses the engines' own default hook entirely. Without this, training
    "Crop & Straightening" would change nothing about an actual edit."""
    import inspect
    from app.delivery import service
    src = inspect.getsource(service)
    assert "crop_style import apply_to_settings" in src
    assert "skip=set(_st_opts.keys())" in src, "UI choices must still win"


def test_an_explicit_ui_choice_beats_the_learned_habit(tmp_path):
    """A learned habit is a better DEFAULT than the built-in one — never an override of a
    value the photographer just set in the panel."""
    cat = _catalog(tmp_path, [(3.0, 0.8)] * 300)
    st = CS.learn_from_catalogs([cat])
    s = StraightenSettings()
    s.max_rotation = 9.0                    # as if the panel sent it
    CS.apply_to_settings(s, None, st, skip={"max_rotation"})
    assert s.max_rotation == 9.0, "the learned style overrode an explicit UI choice"
    # ...but an unset field still picks up the habit
    s2 = StraightenSettings()
    CS.apply_to_settings(s2, None, st, skip=set())
    assert s2.max_rotation != 15.0


def test_model_info_reports_the_learned_style():
    """The Edit panel's 'built-in rules · not learned from your catalogs' label can only
    stop lying if the backend tells it a style exists."""
    from app.training.router import api_model_info
    assert "crop_style" in api_model_info()

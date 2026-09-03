"""Each basic slider must be switchable on its own (spec section 12).

Contrast, highlights, shadows, whites and blacks all used to sit behind ONE "tone"
toggle, so "keep the AI's shadows but leave my highlights alone" could not be expressed —
the only choice was all five or none. `slider_enabled` accepts group names, individual
slider names, or a mix, and a bare group name still turns on its whole group so every
existing caller is unchanged.
"""
from __future__ import annotations

import re

import pytest

from app.delivery.xmp import build_xmp
from app.ingest.job_model import Frame
from app.training.develop_params import BY_NAME, slider_enabled


def _frame():
    f = Frame(raw_path="/tmp/A.CR3", basename="A")
    f.resolved_temp, f.resolved_tint, f.resolved_exposure = 5200.0, 5.0, 0.30
    f.develop = {"contrast": -21.0, "highlights": -66.0, "shadows": 62.0,
                 "whites": -54.0, "blacks": 70.0}
    return f


def _attrs(xml):
    return dict(re.findall(r'crs:(\w+)="([^"]*)"', xml))


# ------------------------------------------------------------------ the predicate
def test_none_means_everything_on():
    for n in ("temp_delta", "exposure", "highlights", "blacks"):
        assert slider_enabled(BY_NAME[n], None) is True


def test_a_group_name_turns_on_its_whole_group():
    for n in ("contrast", "highlights", "shadows", "whites", "blacks"):
        assert slider_enabled(BY_NAME[n], {"tone"}) is True
    assert slider_enabled(BY_NAME["temp_delta"], {"wb"}) is True
    assert slider_enabled(BY_NAME["tint_delta"], {"wb"}) is True


def test_an_individual_name_turns_on_only_that_slider():
    en = {"highlights"}
    assert slider_enabled(BY_NAME["highlights"], en) is True
    for n in ("contrast", "shadows", "whites", "blacks", "exposure", "temp_delta"):
        assert slider_enabled(BY_NAME[n], en) is False


def test_names_and_groups_mix_additively():
    """Monotone: adding a name can only ever switch something ON."""
    en = {"wb", "highlights", "shadows"}
    for n in ("temp_delta", "tint_delta", "highlights", "shadows"):
        assert slider_enabled(BY_NAME[n], en) is True
    for n in ("contrast", "whites", "blacks", "exposure"):
        assert slider_enabled(BY_NAME[n], en) is False


# ------------------------------------------------------------------ end to end
def test_the_spec_scenario_writes_exactly_the_chosen_sliders():
    """WB on, Exposure off, Contrast on, Highlights on, Shadows off."""
    xml = build_xmp(_frame(), apply_groups=["wb", "contrast", "highlights"])
    a = _attrs(xml)
    assert a.get("WhiteBalance") == "Custom"
    assert "Temperature" in a and "Tint" in a
    assert "Contrast2012" in a and "Highlights2012" in a
    assert "Exposure2012" not in a, "exposure was written while toggled off"
    assert "Shadows2012" not in a, "shadows was written while toggled off"
    assert "Whites2012" not in a and "Blacks2012" not in a


def test_one_tone_slider_alone_leaves_the_other_four_untouched():
    a = _attrs(build_xmp(_frame(), apply_groups=["shadows"]))
    assert "Shadows2012" in a
    for k in ("Contrast2012", "Highlights2012", "Whites2012", "Blacks2012"):
        assert k not in a


def test_the_legacy_tone_group_still_writes_all_five():
    a = _attrs(build_xmp(_frame(), apply_groups=["tone"]))
    for k in ("Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012"):
        assert k in a, f"{k} missing — the group toggle regressed"


def test_temperature_and_tint_are_separately_switchable():
    a = _attrs(build_xmp(_frame(), apply_groups=["temp_delta"]))
    assert a.get("WhiteBalance") == "Custom", (
        "WhiteBalance must be Custom whenever either WB value is written — 'As Shot' "
        "makes Lightroom discard it")
    assert "Temperature" in a and "Tint" not in a

    b = _attrs(build_xmp(_frame(), apply_groups=["tint_delta"]))
    assert b.get("WhiteBalance") == "Custom"
    assert "Tint" in b and "Temperature" not in b


def test_an_empty_toggle_set_writes_no_develop_settings():
    """Everything off means the AI touches nothing at all."""
    a = _attrs(build_xmp(_frame(), apply_groups=[]))
    for k in ("Temperature", "Tint", "Exposure2012", "Contrast2012",
              "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012"):
        assert k not in a


def test_default_none_still_writes_the_full_recipe():
    a = _attrs(build_xmp(_frame(), apply_groups=None))
    assert a.get("WhiteBalance") == "Custom"
    for k in ("Temperature", "Tint", "Exposure2012"):
        assert k in a

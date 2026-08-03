"""SplitToning: the photographer's signature grade must reach the catalog.

Measured across all three trained catalogs (24,000 photos), SplitToning is used on 99.3%
of photos and is CONSTANT: shadow hue 47 / sat 15 / highlight hue 34 / balance 40. It is
their look. It was previously in no model target and written NOWHERE, so every AI edit
silently dropped it — the one part of the grade they never vary was the part we lost.

A learned target that never reaches the catalog is worth nothing, so these tests pin the
whole path: it is a target, an aspect can reach it, and develop_lua emits the crs keys.
"""
from __future__ import annotations

from app.delivery.catalog_write import develop_lua
from app.ingest.job_model import Frame
from app.training.admin_train import aspect_targets
from app.training.develop_params import BY_NAME, TARGET_NAMES, ui_group

SPLIT = ["split_shadow_hue", "split_shadow_sat",
         "split_highlight_hue", "split_highlight_sat", "split_balance"]


def test_split_toning_is_a_learnable_target():
    for n in SPLIT:
        assert n in TARGET_NAMES, f"{n} is not a target — the model can never learn it"


def test_an_aspect_can_actually_reach_it():
    """A target no aspect covers is unreachable: every real training run picks aspects,
    so it would train only when someone leaves them all blank."""
    reachable = set(aspect_targets(["profile"]))
    for n in SPLIT:
        assert n in reachable, f"{n} belongs to no aspect — no training run can reach it"


def test_it_rides_in_the_color_ui_group():
    """The edit screen enables groups by name; 'split' is not one the UI sends, so these
    params must present as 'color' or the writer filters them all out."""
    for n in SPLIT:
        assert ui_group(BY_NAME[n]) == "color"


def _frame():
    f = Frame(raw_path="/x/X.CR3", basename="X")
    f.develop = {"split_shadow_hue": 47.0, "split_shadow_sat": 15.0,
                 "split_highlight_hue": 34.0, "split_highlight_sat": 6.0,
                 "split_balance": 40.0}
    return f


def test_the_grade_is_written_into_the_catalog():
    lua = develop_lua(_frame(), None, ["color"], None, ai_profile=True)
    assert "SplitToningShadowHue = 47" in lua
    assert "SplitToningShadowSaturation = 15" in lua
    assert "SplitToningHighlightHue = 34" in lua
    assert "SplitToningHighlightSaturation = 6" in lua
    assert "SplitToningBalance = 40" in lua


def test_colour_off_means_no_grade():
    """Ticking off colour must drop it, like every other colour param."""
    lua = develop_lua(_frame(), None, ["tone"], None, ai_profile=True)
    assert "SplitToning" not in lua


def test_ai_profile_off_means_no_grade():
    lua = develop_lua(_frame(), None, ["color"], None, ai_profile=False)
    assert "SplitToning" not in lua

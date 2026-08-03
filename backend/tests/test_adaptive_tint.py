"""Adaptive per-photo tint — TWO gates: consistent by default; deviate ONLY when the tint
strongly disagrees with the cluster AND the colour TEMPERATURE confirms a real light change.

This is what separates a genuine lighting change (flash / LED stage / sunset / indoor->
outdoor / tungsten — all move temperature) from a subject-colour cast (white dress, gold,
skin, flowers, noise — tint skews but temperature holds).
"""
from __future__ import annotations

from app.wb.resolver import (_adaptive_tint, _lighting_changed, ADAPTIVE_TINT,
                             ADAPTIVE_TINT_DEV, ADAPTIVE_TINT_DEV_HIGH)


def test_adaptive_is_off_by_default():
    assert ADAPTIVE_TINT is False, "scene-consistent tint must be the default"


# --- gate 2: did the light actually change? ------------------------------------
def test_lighting_change_needs_a_real_temp_shift():
    # 1500 K off a tight cluster -> a real light change (sunset/tungsten/flash).
    assert _lighting_changed(6500.0, 5000.0, 200.0) is True
    # 150 K off -> within a daylight run, not a light change.
    assert _lighting_changed(5150.0, 5000.0, 200.0) is False


def test_temp_wobble_inside_a_loose_cluster_is_not_a_change():
    # 400 K off but the cluster itself swings ~500 K -> not an outlier.
    assert _lighting_changed(5400.0, 5000.0, 500.0) is False


# --- the two gates together ----------------------------------------------------
def test_subject_colour_cast_does_NOT_deviate():
    """A red lehenga / gold decor skews TINT hard but the light (temperature) didn't change
    -> lighting_changed False -> hold the median. This is the whole point."""
    v = _adaptive_tint(per_photo=35.0, median=10.0, spread=2.0, lighting_changed=False)
    assert v == 10.0


def test_real_light_change_deviates_bounded():
    """Tint outlier AND the light changed -> deviate toward its own tint, bounded."""
    v = _adaptive_tint(per_photo=35.0, median=10.0, spread=2.0, lighting_changed=True)
    assert v > 10.0 and (v - 10.0) <= ADAPTIVE_TINT_DEV_HIGH + 1e-6


def test_small_tint_diff_holds_even_with_light_change():
    # Light changed but the tint barely moved -> nothing to correct, stay consistent.
    assert _adaptive_tint(per_photo=12.0, median=10.0, spread=1.0, lighting_changed=True) == 10.0


def test_tint_within_cluster_spread_holds():
    # Big absolute tint diff but the cluster tint itself varies that much -> not an outlier.
    assert _adaptive_tint(per_photo=16.0, median=10.0, spread=6.0, lighting_changed=True) == 10.0


def test_negative_deviation_is_symmetric():
    v = _adaptive_tint(per_photo=-20.0, median=10.0, spread=2.0, lighting_changed=True)
    assert v < 10.0 and (10.0 - v) <= ADAPTIVE_TINT_DEV_HIGH + 1e-6

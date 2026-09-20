"""The scene-prior band override, and the two cases the prior must never touch.

These bands are a photographer's explicit, informed override of the module's original
design — indoor floors raised above candle/fairy-light warmth, outdoor ceiling dropped
below shade/overcast reality. Both were accepted with the consequences named. These tests
exist so the override cannot be silently walked back by someone reading the module
docstring and "fixing" it.

They also pin the two exclusions, which are easy to get wrong in a way that looks right:
`correction_strength = 0` does NOT pass a prediction through — `apply_scene_prior` lerps
from the AS-SHOT value, so strength 0 returns as-shot and discards the model entirely.
"""
from __future__ import annotations

import importlib

import pytest

from app.wb import wb_scene_priors as P
from app.wb.prior_clamp import apply_scene_prior

OUTDOOR_KEYS = ("daylight_direct", "golden_hour", "overcast", "open_shade")
INDOOR_KEYS = ("tungsten_indoor", "candle_diya", "string_fairy_lights",
               "sodium_vapor_night", "fluorescent", "cool_led_venue")


# --------------------------------------------------------------------------- bands
@pytest.mark.parametrize("key", OUTDOOR_KEYS)
def test_outdoor_keys_use_the_override_band(key):
    b = P.SCENE_PRIORS[key]
    assert (b.temp_min_k, b.temp_max_k) == (4700.0, 5800.0), key


@pytest.mark.parametrize("key", INDOOR_KEYS)
def test_indoor_keys_use_the_override_band(key):
    b = P.SCENE_PRIORS[key]
    assert (b.temp_min_k, b.temp_max_k) == (3350.0, 4200.0), key


def test_skin_cool_outdoor_no_longer_widens_shade_or_overcast(monkeypatch):
    """The flag still picks tint/strength, but the TEMPERATURE bounds are the same either
    way — previously it widened these two to 5400-7500 / 5800-7200."""
    seen = {}
    for env in ("1", "0"):
        monkeypatch.setenv("CULLEDIT_WB_SKIN_COOL_OUTDOOR", env)
        mod = importlib.reload(P)
        seen[env] = {k: (mod.SCENE_PRIORS[k].temp_min_k, mod.SCENE_PRIORS[k].temp_max_k)
                     for k in ("overcast", "open_shade")}
    monkeypatch.delenv("CULLEDIT_WB_SKIN_COOL_OUTDOOR", raising=False)
    importlib.reload(P)
    assert seen["1"] == seen["0"], seen
    assert seen["1"]["overcast"] == (4700.0, 5800.0)
    assert seen["1"]["open_shade"] == (4700.0, 5800.0)


def test_flash_dominant_uses_the_close_up_indoor_flash_band():
    """A second, later photographer override (see module docstring's "FLASH_DOMINANT
    UPDATE"): close-up on-camera/bounce flash indoors reads warm (mixed with the warm
    ambient/bounce it's filling), not daylight — resolving the prior "open question."
    Moved off the old 5200-5800 K (treated as daylight) to 3400-4200 K, just above the
    generic indoor floor. Strength is 0.75, not a hard 1.00 clamp, because tint was
    explicitly left to "match the photo" rather than pinned to one number."""
    b = P.SCENE_PRIORS["flash_dominant"]
    assert (b.temp_min_k, b.temp_max_k) == (3400.0, 4200.0)
    assert b.correction_strength == pytest.approx(0.75)
    # NOT part of the generic INDOOR override band (3350-4200) — its own, separately
    # named decision with a slightly different floor (3400, not 3350).
    assert b.temp_min_k != P.INDOOR_TEMP_MIN_K


def test_window_indoor_row_is_untouched():
    """A daylight-range reading that happens to occur indoors — trusted as-is."""
    b = P.SCENE_PRIORS["window_indoor"]
    assert (b.temp_min_k, b.temp_max_k, b.tint_min, b.tint_max, b.correction_strength) \
        == (5000.0, 5600.0, 3.0, 8.0, 1.00)


def test_dead_entries_are_left_in_place():
    """Never returned by classify_scene, deliberately not cleaned up in this task."""
    assert P.SCENE_PRIORS["warm_led_banquet"].temp_min_k == 3200.0
    assert P.SCENE_PRIORS["warm_led_banquet"].temp_max_k == 3600.0
    assert P.SCENE_PRIORS["stage_colored"].temp_min_k == 3800.0
    assert P.SCENE_PRIORS["stage_colored"].temp_max_k == 4200.0


def test_tint_bands_and_strengths_were_not_retuned():
    """The override was temperature-only. Spot-check the rows whose tint/strength carry
    meaning, so a future 'tidy-up' that touches them fails here."""
    assert P.SCENE_PRIORS["fluorescent"].tint_min == 15.0
    assert P.SCENE_PRIORS["fluorescent"].tint_max == 25.0
    assert P.SCENE_PRIORS["candle_diya"].correction_strength == 0.55
    assert P.SCENE_PRIORS["string_fairy_lights"].correction_strength == 0.60
    assert P.SCENE_PRIORS["golden_hour"].correction_strength == 0.65
    assert P.SCENE_PRIORS["sodium_vapor_night"].tint_min == -10.0


# --------------------------------------------------------------------------- exclusions
def test_mixed_window_tungsten_is_excluded():
    assert P.prior_applies("mixed_window_tungsten", 0.45) is False


def test_fallback_confidence_is_excluded_but_real_window_indoor_is_not():
    """The exclusion is gated on CONFIDENCE, not the key — the fallback borrows the
    `window_indoor` key, and a genuine window_indoor must still get its band."""
    assert P.prior_applies("window_indoor", P.FALLBACK_CONFIDENCE) is False
    assert P.prior_applies("window_indoor", 0.50) is True
    assert P.prior_applies("window_indoor", 0.85) is True


def test_no_real_classification_falls_under_the_fallback_threshold():
    """0.45 (mixed_window_tungsten) is the lowest confidence any real classification
    returns, so a <=0.30 gate cannot swallow one."""
    assert P.FALLBACK_CONFIDENCE < 0.45


@pytest.mark.parametrize("key,conf", [("mixed_window_tungsten", 0.45),
                                      ("window_indoor", 0.30)])
def test_excluded_cases_would_otherwise_have_been_moved(key, conf):
    """The exclusion is doing real work: with the prior applied these inputs DO move, so
    passing through unchanged is a deliberate outcome rather than a no-op coincidence."""
    pred_t, pred_i = 6800.0, 4.0          # well outside either band
    as_shot_t, as_shot_i = 5200.0, 3.0
    moved_t, _ = apply_scene_prior(pred_t, pred_i, as_shot_t, as_shot_i, key, conf)
    assert moved_t != pred_t, "expected the prior to move this input when applied"
    assert P.prior_applies(key, conf) is False


def test_strength_zero_is_not_a_passthrough():
    """Why the exclusion lives at the call site and not as `correction_strength: 0`.

    apply_scene_prior lerps FROM the as-shot value, so strength 0 returns as-shot and
    throws the prediction away — the opposite of passing through. Pinned because it is a
    plausible-looking implementation that would silently deliver as-shot WB.
    """
    import app.wb.prior_clamp as PC
    from app.wb.wb_scene_priors import ScenePrior
    zero = ScenePrior(4000.0, 4500.0, 0.0, 5.0, 0.0)
    # Inject into the dict prior_clamp actually reads. `importlib.reload` elsewhere in
    # this file rebinds wb_scene_priors.SCENE_PRIORS to a NEW dict while prior_clamp keeps
    # its reference to the original, so injecting via P would land in the wrong one.
    PC.SCENE_PRIORS["__zero_probe__"] = zero
    try:
        pred_t, as_shot_t = 6800.0, 5200.0
        out_t, _ = apply_scene_prior(pred_t, 0.0, as_shot_t, 0.0, "__zero_probe__", 1.0)
        assert out_t == pytest.approx(as_shot_t)   # as-shot, NOT pred
        assert out_t != pytest.approx(pred_t)
    finally:
        PC.SCENE_PRIORS.pop("__zero_probe__", None)


# --------------------------------------------------------------------------- clamping
def test_outdoor_ceiling_clips_shade_as_intended():
    """The accepted tradeoff: a legitimately ~7000 K open-shade frame is pulled toward
    5800 K. Uses the band's own clamp so the test states the band's behaviour, not the
    blended result."""
    b = P.SCENE_PRIORS["open_shade"]
    assert b.clamp_temp(7000.0) == 5800.0
    assert b.clamp_temp(4000.0) == 4700.0
    assert b.clamp_temp(5200.0) == 5200.0


def test_indoor_floor_lifts_candlelight_as_intended():
    """The other accepted tradeoff: candlelight at ~2700 K is lifted to the 3350 K floor."""
    b = P.SCENE_PRIORS["candle_diya"]
    assert b.clamp_temp(2700.0) == 3350.0
    assert b.clamp_temp(4600.0) == 4200.0
    assert b.clamp_temp(3800.0) == 3800.0


def test_tint_is_never_clamped_by_the_resolver_default():
    """The bands carry tint ranges, but the call site gates them behind
    scene_prior_clamp_tint, which is off by default."""
    from app.config import SETTINGS
    assert getattr(SETTINGS.wb, "scene_prior_clamp_tint", False) is False

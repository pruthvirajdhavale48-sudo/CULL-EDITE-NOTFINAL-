"""Scene-prior bands for white balance — the single source of truth for what Kelvin/tint
a given wedding-lighting scene may plausibly land in.

WHY THIS EXISTS. The delta-from-as-shot WB model has no scene-conditioned prior: a 3200 K
tungsten reception frame and a 5500 K outdoor ceremony frame are corrected by the same
unconstrained head, so a prediction can drift into a band a human editor would never pick
(outdoor rendered blue, indoor rendered too warm). These bands let an inference-time layer
soft-clamp each prediction into the band the frame actually belongs to, BEFORE cluster-median
aggregation — the model, training, and heteroscedastic heads are untouched.

EVERYTHING TUNABLE LIVES HERE. The band edges, tint ranges, per-scene correction strength,
and the golden-hour window are module-level constants so there is exactly one place to tune
and no magic numbers in the logic files (scene_classifier / prior_clamp).

TINT SIGN CONVENTION matches Lightroom `crs:Tint` used by the sidecar writer: POSITIVE =
magenta, negative = green. The band tint_min/tint_max are in those same units.

`correction_strength` (0.0-1.0) is how far toward the scene's neutral a frame may EVER be
pulled. It is deliberately < 1.0 for scenes whose warmth is the point — golden hour, candle/
diya, fairy lights, coloured stage — so the layer never sterilises an intentionally warm look.

--------------------------------------------------------------------------------------
BAND OVERRIDE (photographer's explicit, informed call — do not "correct" these back)

The indoor and outdoor temperature bounds below are NOT the values this module was
originally designed around. They were set deliberately, with the consequences named:

  OUTDOOR  -> 4700-5800 K for daylight_direct, golden_hour, overcast, open_shade.
      This removes the headroom the skin-tone stage was relying on for shade/overcast
      (previously 5400-7500 / 5800-7200). Shade and overcast frames that are legitimately
      6500-7500 K as-shot are pulled down to 5800 K. That is the intended behaviour.
      NOTE these two keys no longer widen under SKIN_COOL_OUTDOOR: the flag still selects
      their tint band and strength, but the TEMPERATURE bounds are 4700-5800 either way.

  INDOOR   -> 3350-4200 K for tungsten_indoor, candle_diya, string_fairy_lights,
      sodium_vapor_night, fluorescent, cool_led_venue.
      This raises the deliberately warm floors for candle_diya (was 2500-2900) and
      string_fairy_lights (was 2800-3200) by 450-1150 K, which runs against the
      "never sterilise an intentionally warm look" intent stated above. Accepted.

One key is deliberately NOT in either group and keeps its original band:
  window_indoor   — a daylight-range reading that happens to occur indoors; trusted as-is.

FLASH_DOMINANT UPDATE (photographer's explicit call, resolving the prior "open question"):
  close-up on-camera/bounce flash indoors was found to read WARM, not daylight — the flash's
  own output is roughly neutral, but at close range the warm ambient/bounce it mixes with
  dominates the frame's overall cast. Band moved from the old 5200-5800 K (treated as
  effectively daylight) to 3400-4200 K, just above the generic INDOOR floor. Tint is not
  pinned to a specific value ("adjust according to photo/as-shot, whatever looks correct
  around that temperature" — no fixed number given), so `correction_strength` is set lower
  (0.75, not the 1.00 a hard clamp would use) to keep the frame's own as-shot reading as the
  dominant input and the band as a plausibility bound, not a forced target — the same pattern
  already used for golden_hour/candle_diya/string_fairy_lights above. NOT changed: the
  EXPOSURE-side treatment of flash_dominant in resolver.py (its EV-normalization band and
  outdoor-like exposure weighting) — that governs brightness, not color, and this instruction
  was scoped to white balance only.

Two cases are excluded from the prior ENTIRELY, at the call site rather than here (see
resolver.py's scene-prior block): `mixed_window_tungsten`, and any classification returning
FALLBACK_CONFIDENCE. Their rows below are kept as documentation of what the band WOULD be.

  Why not just set correction_strength to 0 for those? Because 0 does not mean "pass
  through". `apply_scene_prior` computes `_lerp(as_shot_temp_k, soft_temp, strength)`, so
  strength 0 returns the AS-SHOT temperature and discards the model's prediction outright —
  the opposite of a pass-through. The exclusion has to happen before the call.
--------------------------------------------------------------------------------------
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenePrior:
    """A plausible white-balance band for one lighting scene. Frozen: bands are constants."""
    temp_min_k: float
    temp_max_k: float
    tint_min: float
    tint_max: float
    correction_strength: float   # 0.0-1.0; how far toward this band a frame may be pulled

    def clamp_temp(self, temp_k: float) -> float:
        return min(self.temp_max_k, max(self.temp_min_k, temp_k))

    def clamp_tint(self, tint: float) -> float:
        return min(self.tint_max, max(self.tint_min, tint))

    def contains_temp(self, temp_k: float) -> bool:
        return self.temp_min_k <= temp_k <= self.temp_max_k


# When ON (default), COOL-OUTDOOR shade/overcast get WIDE bands so the light-condition clamp no
# longer pulls a skin-warmed result back toward cool — the skin refinement gets the final say on
# those scenes (user preference). Reversible: CULLEDIT_WB_SKIN_COOL_OUTDOOR=0 restores the tight
# bands (byte-identical to before). Only shade/overcast are affected; daylight/indoor are untouched.
#
# SINCE THE BAND OVERRIDE (see module docstring) this flag no longer affects the TEMPERATURE
# bounds of open_shade/overcast — both branches are 4700-5800 K. It still selects their tint
# band and correction strength, which the override deliberately left alone.
import os as _os
SKIN_COOL_OUTDOOR = _os.environ.get("CULLEDIT_WB_SKIN_COOL_OUTDOOR", "1") not in ("0", "", "false")

# --- the override bounds, named once so the table cannot drift from the decision ---
INDOOR_TEMP_MIN_K: float = 3350.0
INDOOR_TEMP_MAX_K: float = 4200.0
OUTDOOR_TEMP_MIN_K: float = 4700.0
OUTDOOR_TEMP_MAX_K: float = 5800.0

_IN_LO, _IN_HI = INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K
_OUT_LO, _OUT_HI = OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K

# The bands. Keys are the scene_key strings scene_classifier returns.
SCENE_PRIORS: dict[str, ScenePrior] = {
    # --- OUTDOOR: 4700-5800 K (override) ---
    "daylight_direct":       ScenePrior(_OUT_LO, _OUT_HI, -3.0,  5.0, 1.00),
    "open_shade":            ScenePrior(_OUT_LO, _OUT_HI, -2.0, 10.0, 0.70) if SKIN_COOL_OUTDOOR
                             else ScenePrior(_OUT_LO, _OUT_HI,  2.0,  8.0, 0.80),
    "overcast":              ScenePrior(_OUT_LO, _OUT_HI, -2.0,  8.0, 0.85) if SKIN_COOL_OUTDOOR
                             else ScenePrior(_OUT_LO, _OUT_HI,  3.0,  8.0, 0.90),
    "golden_hour":           ScenePrior(_OUT_LO, _OUT_HI,  8.0, 12.0, 0.65),

    # --- trusted as-is, NOT part of the override ---
    "window_indoor":         ScenePrior(5000.0, 5600.0,  3.0,  8.0, 1.00),

    # --- INDOOR: 3350-4200 K (override) ---
    "tungsten_indoor":       ScenePrior(_IN_LO, _IN_HI,  8.0, 12.0, 0.90),
    "fluorescent":           ScenePrior(_IN_LO, _IN_HI, 15.0, 25.0, 1.00),
    "cool_led_venue":        ScenePrior(_IN_LO, _IN_HI, 10.0, 15.0, 0.95),
    "string_fairy_lights":   ScenePrior(_IN_LO, _IN_HI,  3.0,  8.0, 0.60),
    "candle_diya":           ScenePrior(_IN_LO, _IN_HI,  3.0,  8.0, 0.55),
    "sodium_vapor_night":    ScenePrior(_IN_LO, _IN_HI, -10.0, 0.0, 0.50),

    # --- excluded at the call site; row kept as documentation only ---
    "mixed_window_tungsten": ScenePrior(4200.0, 4600.0,  6.0, 10.0, 0.85),

    # --- close-up flash indoor: 3400-4200 K (photographer's explicit call; see module
    #     docstring "FLASH_DOMINANT UPDATE" for why this moved off the old daylight-range
    #     band, and why strength is 0.75 rather than a hard 1.00 clamp) ---
    "flash_dominant":        ScenePrior(3400.0, 4200.0,  4.0, 10.0, 0.75),

    # --- never returned by scene_classifier; left in place, not in scope to remove ---
    "warm_led_banquet":      ScenePrior(3200.0, 3600.0,  6.0, 10.0, 0.85),
    "stage_colored":         ScenePrior(3800.0, 4200.0, -2.0,  5.0, 0.50),
}

# Scenes the prior is never applied to. `mixed_window_tungsten` is the genuinely ambiguous
# warm-neutral zone (confidence 0.45) — there is no band anyone can defend for it, so the
# prediction passes through untouched rather than being pulled toward a guess.
PRIOR_EXCLUDED_SCENES: frozenset[str] = frozenset({"mixed_window_tungsten"})

# Golden-hour local-time window (24h clock, hour as a float). Tunable here, never inline.
# The classifier treats a warm-ish frame captured in this window as golden_hour.
GOLDEN_HOUR_START_H: float = 16.5   # 16:30
GOLDEN_HOUR_END_H: float = 18.75    # 18:45

# EV disambiguation thresholds (scene light level from ISO/shutter/aperture). Below LOW ≈
# indoor/night; above HIGH ≈ outdoor daylight. Between = ambiguous.
EV_INDOOR_MAX: float = 7.0
EV_OUTDOOR_MIN: float = 12.0

# Fallback when no as-shot Kelvin is available at all — a weak, neutral indoor guess.
FALLBACK_SCENE: str = "window_indoor"
FALLBACK_CONFIDENCE: float = 0.30


def prior_applies(scene_key: str, confidence: float) -> bool:
    """Should the scene prior be applied to this classification at all?

    Two exclusions, both deliberate:

      * `mixed_window_tungsten` — see PRIOR_EXCLUDED_SCENES.
      * anything at FALLBACK_CONFIDENCE — that is `classify_scene` saying "I had no as-shot
        Kelvin to work with", not a classification. Gated on the CONFIDENCE, not the key,
        because the fallback borrows the `window_indoor` key: a real `window_indoor` at 0.5+
        is a genuine reading and must still get its band. No other scene returns <= 0.30
        (the next lowest is 0.45), so this threshold cannot catch a real classification.
    """
    if scene_key in PRIOR_EXCLUDED_SCENES:
        return False
    if float(confidence) <= FALLBACK_CONFIDENCE:
        return False
    return True

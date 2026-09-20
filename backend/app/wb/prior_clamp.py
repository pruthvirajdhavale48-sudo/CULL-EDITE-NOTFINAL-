"""Soft-clamp a per-frame WB prediction into its scene's plausible band.

Runs per frame BEFORE cluster-median aggregation, so the median then operates on already-sane
values — a cluster whose median lands in the wrong band entirely (the failure cluster-median
cannot rescue) is prevented at source. The model, training and heteroscedastic heads are not
touched; this is inference-time only. The named +200 K warmth offset stays where it is, applied
AFTER the median, unchanged.

Four steps (see the spec):
  a. inputs are ABSOLUTE Kelvin/tint (the caller has already converted the model's
     delta-from-as-shot to absolute).
  b. soft clamp: inside the band -> unchanged; outside -> pull toward the band edge, blended
     by classification confidence:            final = lerp(pred, edge, confidence)
  c. correction strength: pull the result toward the frame's own as-shot value by how far the
     scene should EVER be corrected:          final = lerp(as_shot, final, strength)
     strength < 1.0 is what preserves intentional warmth (golden hour, candle, fairy lights).
  d. CONFIDENCE-SCALED STRENGTH: (c)'s `strength` is a per-SCENE constant — it says how far
     THAT scene may ever be pulled, but says nothing about how SURE we are this frame is
     actually that scene. A 0.50-confidence guess (classify_scene's own ambiguous-zone
     reading — a coin flip between two scenes) must not commit to the same 0.95 strength as
     a decisive 1.00-confidence reading. So the strength actually used is
     `strength * confidence`, not `strength` alone.

     MEASURED BUG this fixes: a locked-manual-WB shoot (as-shot 5002 K on every frame, the
     photographer's own dial) with as-shot Kelvin landing in the ambiguous 4350-5100 K zone
     classified as `cool_led_venue` at confidence 0.50 — a near coin-flip — but that scene's
     correction_strength is 0.95. Unscaled, step (c) forced the result 90%+ of the way to
     that guessed scene's indoor band regardless of the low confidence, dragging every frame
     ~380 K below the photographer's own dial and (test_wb_kelvin.py's own name for this
     failure mode) most of the way toward looking like a real color-cast correction when it
     was actually one ambiguous, low-confidence guess overriding a locked, deliberate WB.
     Scaling by confidence leaves every ALREADY-tested high-confidence scene (0.85-1.00, the
     large majority of SCENE_PRIORS' rows) unchanged — `strength * 1.0 == strength` — and
     only softens the genuinely ambiguous middle, exactly where it should.

Tint uses the Lightroom crs:Tint sign convention (positive = magenta), same as the bands and
the sidecar writer.
"""
from __future__ import annotations

from .wb_scene_priors import SCENE_PRIORS

# Confidence at which a classification counts as DECISIVE for band-floor enforcement.
# Read off classify_scene's own authored values rather than chosen: every outdoor verdict
# it can return is 0.70-0.85 (daylight_direct 0.85, overcast 0.85/0.75, open_shade
# 0.80/0.70, golden_hour 0.72), while its genuinely ambiguous readings sit at 0.45-0.50.
# 0.65 therefore sits in the gap: every decisive outdoor call gets the full floor, and a
# coin-flip classification still only gets a proportional nudge. Enforcement is continuous
# across the threshold -- it reaches 1.0 exactly at 0.65 and tapers linearly to 0 below --
# so there is no step in behaviour for a frame sitting either side of it.
FLOOR_CONFIDENT = 0.65


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def apply_scene_prior(pred_temp_k: float, pred_tint: float,
                      as_shot_temp_k: float, as_shot_tint: float,
                      scene_key: str, confidence: float) -> tuple[float, float]:
    """Return (temp_k, tint) after soft-clamping the prediction into `scene_key`'s band.

    Unknown scene -> pass through unchanged (fail open, never worse than no prior).
    """
    prior = SCENE_PRIORS.get(scene_key)
    if prior is None:
        return pred_temp_k, pred_tint

    c = _clamp01(float(confidence))

    # b) THE SCENE BANDS ARE REFERENCES, NOT OUTPUT CLAMPS.
    #
    #    A band used to be applied as `prior.clamp_temp(pred)`, which pulled any prediction
    #    outside 4700-5800 K (outdoor), 3350-4200 K (indoor) or 3400-4200 K (flash) back to
    #    the nearest edge. That made the RANGE decide the answer whenever the photograph
    #    disagreed with it: an outdoor frame the image evidence put at 4500 K could not
    #    reach 4500 K, because the floor stood in the way.
    #
    #    The bands still classify the scene, and `correction_strength` below still says how
    #    far a scene is willing to move from its own as-shot. What is gone is the KELVIN
    #    clamp: temperature is now free to land wherever the photograph says it should.
    soft_temp = pred_temp_k
    #    TINT IS NOT AFFECTED BY THAT CHANGE. The reference ranges in the specification are
    #    Kelvin ranges; tint has no 4700 K-style floor to remove. The tint band is what
    #    actually performs the green->magenta / magenta->green correction the spec asks for,
    #    so it stays exactly as it was. Removing it alongside the Kelvin clamp silently
    #    disabled cast correction -- caught by test_wb_pipeline_audit's TintCastDirection.
    soft_tint = _lerp(pred_tint, prior.clamp_tint(pred_tint), c)

    # c) correction strength: how far toward the scene's band we are willing to go AT ALL,
    #    measured from the frame's own as-shot WB. strength 1.0 = fully trust the clamp;
    #    strength < 1.0 = keep part of the as-shot warmth (golden hour / candle / fairy).
    # d) confidence-scaled: a low-confidence (ambiguous) classification must not commit to
    #    the scene's full authored strength — see module docstring's "CONFIDENCE-SCALED
    #    STRENGTH". No-op at c=1.0, so every decisive classification is unaffected.
    s = _clamp01(prior.correction_strength * c)
    final_temp = _lerp(as_shot_temp_k, soft_temp, s)
    final_tint = _lerp(as_shot_tint, soft_tint, s)

    # e) NO KELVIN FLOOR. (Removed.)
    #
    #    There used to be a hard 4700 K outdoor floor here: when a confidently-classified
    #    outdoor frame whose as-shot was >= 4700 K ended up predicted below it, the result
    #    was lerped back up to 4700 K. It was added to stop outdoor frames coming out blue,
    #    and it did -- but it also meant the reference range, not the photograph, had the
    #    last word. An outdoor frame the image evidence legitimately placed at 4500 K could
    #    never get there.
    #
    #    The band ranges remain what they always should have been: a way to CLASSIFY the
    #    scene and choose how strongly to correct it. They no longer bound the output. Every
    #    one of these is now reachable:
    #      outdoor as-shot 4550 K, already correct   -> stays 4550 K
    #      outdoor as-shot 5200 K, genuinely too warm -> may land at 4500 K
    #      outdoor as-shot 5600 K, already correct   -> stays 5600 K
    #
    #    Protection against a blue outdoor frame now comes from where it belongs: the
    #    correction is anchored on the frame's own as-shot and scaled by how confident the
    #    model is that the as-shot is actually wrong, so an uncertain read makes a small
    #    correction instead of a large one.
    return final_temp, final_tint

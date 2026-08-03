"""Soft-clamp a per-frame WB prediction into its scene's plausible band.

Runs per frame BEFORE cluster-median aggregation, so the median then operates on already-sane
values — a cluster whose median lands in the wrong band entirely (the failure cluster-median
cannot rescue) is prevented at source. The model, training and heteroscedastic heads are not
touched; this is inference-time only. The named +200 K warmth offset stays where it is, applied
AFTER the median, unchanged.

Three steps (see the spec):
  a. inputs are ABSOLUTE Kelvin/tint (the caller has already converted the model's
     delta-from-as-shot to absolute).
  b. soft clamp: inside the band -> unchanged; outside -> pull toward the band edge, blended
     by classification confidence:            final = lerp(pred, edge, confidence)
  c. correction strength: pull the result toward the frame's own as-shot value by how far the
     scene should EVER be corrected:          final = lerp(as_shot, final, strength)
     strength < 1.0 is what preserves intentional warmth (golden hour, candle, fairy lights).

Tint uses the Lightroom crs:Tint sign convention (positive = magenta), same as the bands and
the sidecar writer.
"""
from __future__ import annotations

from .wb_scene_priors import SCENE_PRIORS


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

    # b) soft clamp toward the band edge, blended by confidence. Inside the band the edge
    #    equals the prediction, so soft == pred and nothing moves.
    soft_temp = _lerp(pred_temp_k, prior.clamp_temp(pred_temp_k), c)
    soft_tint = _lerp(pred_tint, prior.clamp_tint(pred_tint), c)

    # c) correction strength: how far toward the scene's band we are willing to go AT ALL,
    #    measured from the frame's own as-shot WB. strength 1.0 = fully trust the clamp;
    #    strength < 1.0 = keep part of the as-shot warmth (golden hour / candle / fairy).
    s = _clamp01(prior.correction_strength)
    final_temp = _lerp(as_shot_temp_k, soft_temp, s)
    final_tint = _lerp(as_shot_tint, soft_tint, s)
    return final_temp, final_tint

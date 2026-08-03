"""Confidence fusion — four opinions in, one decision out.

Each estimator returns an angle and a self-assessed confidence. Fusion combines them
with SCENE-ADAPTIVE weights (a portrait must not be levelled by background lines; a
cathedral must not be levelled by one guest's tilted head) and then decides whether
the result is trustworthy enough to act on.

The decision is deliberately conservative. A photographer's own deliberate 2° tilt
that we "correct" is a worse failure than a 2° tilt we leave alone, because the first
is destructive and invisible until they open the catalog. So:

  * the weighted angle must clear `confidence_threshold` (default 0.80);
  * estimators that DISAGREE cancel each other out — agreement is a multiplier, not
    an afterthought;
  * rotations beyond `max_rotation` are refused outright, not clamped, because an
    estimate that extreme is far more likely to be wrong than to be a real 20° tilt;
  * rotations below `min_rotation` are dropped as noise (no crop, no history step).

Every rejection carries a human-readable `reason`, which is what the review UI shows.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from .result import Estimate, StraightenResult
from .settings import ESTIMATOR_RELIABILITY, StraightenSettings, calibrate

# Two estimators within this many degrees are telling the same story.
AGREE_BAND_DEG = 1.5
# How much a lone estimator (nothing to corroborate it) is discounted.
SOLO_PENALTY = 0.80


def _weighted_median(vals: np.ndarray, wts: np.ndarray) -> float:
    """The consensus angle: robust to a single estimator being badly wrong."""
    order = np.argsort(vals)
    v, w = vals[order], wts[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2.0)])


def fuse(estimates: Dict[str, Estimate], scene: str,
         settings: StraightenSettings) -> Tuple[float, float, float]:
    """(angle, confidence, agreement) from the per-estimator opinions."""
    weights = settings.weights_for(scene)

    contrib = []           # (angle, effective_weight, effective_confidence)
    for key, est in estimates.items():
        if est is None or not est.ok:
            continue
        w = float(weights.get(key, 0.0))
        if w <= 0.0:
            continue
        # Scale the estimator's own confidence by its measured track record, so a cue
        # that is right 60% of the time cannot outvote — or veto — one that is right 98%.
        conf = est.confidence * ESTIMATOR_RELIABILITY.get(key, 0.5)
        contrib.append((est.angle, w * conf, conf))

    if not contrib:
        return 0.0, 0.0, 0.0

    angles = np.array([c[0] for c in contrib])
    wts = np.array([c[1] for c in contrib])
    if wts.sum() <= 0:
        return 0.0, 0.0, 0.0

    # Robust step: find the consensus, then DROP the estimators that dissent from it
    # rather than averaging them in or letting them scare us off the answer.
    #
    # A guest tilting their head disagrees with a confidently-measured wall. That is not
    # evidence the wall is wrong, and treating it as a reason for doubt is what cut the
    # straightening rate by two thirds. The dissenter is discarded; what it costs us is
    # only the weight it would have added — so a weak cue dropping out barely dents the
    # confidence, while losing the line estimator guts it.
    consensus = _weighted_median(angles, wts)
    inlier = np.abs(angles - consensus) <= AGREE_BAND_DEG
    if not inlier.any():                     # can't happen (the median is its own inlier)
        inlier = np.ones(len(angles), dtype=bool)

    agreement = float(wts[inlier].sum() / wts.sum())
    angles, wts = angles[inlier], wts[inlier]
    contrib = [c for c, keep in zip(contrib, inlier) if keep]

    angle = float(np.average(angles, weights=wts))

    # Confidence has two parts, and conflating them was a bug worth naming: an
    # architecture shot HAS no faces, so if the total scene weight were the divisor,
    # the face and pose shares would be permanently unreachable and even flawless line
    # detection could never clear the 0.80 gate. The scene's own strongest cue firing
    # perfectly must be able to reach certainty.
    #
    #   quality  — how sure the estimators that DID speak are (weighted by their say).
    #   coverage — how much of the scene's expected evidence turned up at all.
    #
    # Coverage discounts rather than caps: a lone weak face on a cathedral shot gets
    # cut down hard, while strong lines on that same shot are allowed to be trusted.
    base_w = np.array([weights.get(k, 0.0) for k, e in estimates.items()
                       if e is not None and e.ok and weights.get(k, 0.0) > 0])
    quality = float(wts.sum() / max(base_w.sum(), 1e-6))     # weighted mean confidence

    total_possible = sum(weights.get(k, 0.0) for k in estimates)
    coverage = float(base_w.sum() / max(total_possible, 1e-6))

    conf = quality * (0.60 + 0.40 * coverage) * agreement
    if len(contrib) == 1:
        conf *= SOLO_PENALTY

    conf = float(np.clip(conf, 0.0, 1.0))
    if settings.calibrate:
        # Turn the raw agreement score into an honest probability, so the user's
        # threshold is a statement about accuracy and not an arbitrary dial.
        conf = calibrate(conf)

    return angle, conf, agreement


def decide(angle: float, confidence: float, settings: StraightenSettings) -> Tuple[float, str]:
    """(applied_rotation, reason). Returns 0.0 when we refuse to rotate."""
    if confidence < settings.confidence_threshold:
        return 0.0, (f"Not confident enough ({confidence:.0%} < "
                     f"{settings.confidence_threshold:.0%}) — left as shot")

    if abs(angle) > settings.max_rotation:
        # NOT clamped: an estimate this large is far likelier to be a bad read than a
        # genuine 20° tilt, and clamping would silently apply the bad read at 15°.
        return 0.0, (f"Estimated {angle:+.1f}° exceeds the {settings.max_rotation:.0f}° "
                     f"limit — left as shot (likely a misread)")

    if abs(angle) < settings.min_rotation:
        return 0.0, f"Already level ({angle:+.2f}°)"

    return angle, f"Straightened {angle:+.2f}° ({confidence:.0%} confidence)"

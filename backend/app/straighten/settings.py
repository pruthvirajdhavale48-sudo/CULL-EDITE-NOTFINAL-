"""Tunable settings for AI Auto-Straightening. No magic numbers live in the code —
every threshold, weight and limit is declared here and is user-overridable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

# Scene types the weighting adapts to.
PORTRAIT = "portrait"
COUPLE = "couple"
GROUP = "group"
INDOOR = "indoor"
OUTDOOR = "outdoor"
ARCHITECTURE = "architecture"
LANDSCAPE = "landscape"
UNKNOWN = "unknown"

SCENES = (PORTRAIT, COUPLE, GROUP, INDOOR, OUTDOOR, ARCHITECTURE, LANDSCAPE, UNKNOWN)

# Per-scene estimator weights. They need not sum to 1 — fusion normalises by the
# weight of the estimators that actually produced an answer, so a missing signal
# simply hands its share to the others rather than dragging the result to zero.
DEFAULT_WEIGHTS: Dict[str, Dict[str, float]] = {
    PORTRAIT:     {"face": 0.45, "pose": 0.30, "lines": 0.15, "vp": 0.10},
    COUPLE:       {"face": 0.40, "pose": 0.28, "lines": 0.20, "vp": 0.12},
    GROUP:        {"face": 0.35, "pose": 0.20, "lines": 0.28, "vp": 0.17},
    INDOOR:       {"face": 0.20, "pose": 0.10, "lines": 0.42, "vp": 0.28},
    OUTDOOR:      {"face": 0.25, "pose": 0.15, "lines": 0.35, "vp": 0.25},
    ARCHITECTURE: {"face": 0.10, "pose": 0.10, "lines": 0.45, "vp": 0.35},
    LANDSCAPE:    {"face": 0.15, "pose": 0.05, "lines": 0.25, "vp": 0.55},
    UNKNOWN:      {"face": 0.30, "pose": 0.15, "lines": 0.35, "vp": 0.20},
}


# How often each estimator's angle is actually within 1° of the truth, measured on the
# user's own galleries (tools/calibrate_straighten.py). These are PRIORS: an estimator's
# self-reported confidence is scaled by its track record before fusion.
#
# This exists because reliability varies enormously between cues, and without it a
# frequent-but-mediocre estimator drags down a rare-but-excellent one: faces fire on
# most photos and are right 59% of the time, lines fire less often and are right 98%.
# Treating their disagreement symmetrically let the worse signal veto the better one and
# cut the straightening rate by two thirds. Evidence is not all worth the same.
ESTIMATOR_RELIABILITY: Dict[str, float] = {
    "lines": 0.98,      # 0.12° median error — the workhorse
    "vp": 0.65,         # 0.54° median error
    "face": 0.60,       # 0.43° median error, but heads tilt independently of cameras
    "pose": 0.45,       # shoulders lean; weakest signal, used only when the face is hidden
}

# Confidence calibration (Platt scaling): reported = sigmoid(a·raw + b).
#
# The estimators' raw agreement score is discriminative but it is NOT a probability —
# left raw, a "0.80 threshold" is a meaningless number the user can't reason about, and
# on real photos the raw score tops out around 0.6 so an 0.80 gate would straighten
# nothing at all. These coefficients map it onto the measured probability that the
# correction is within 1° of the truth, so `confidence_threshold = 0.80` really does
# mean "only straighten when it's at least 80% likely to be right".
#
# Fitted on 120 real wedding previews × 8 synthetic tilts (960 samples). Measured
# operating points, which are what the threshold slider is really choosing between:
#
#     threshold   straightened   correct
#        0.90          12%         94%
#        0.80          18%         92%     <- default
#        0.70          27%         88%
#        0.60          39%         78%
#
# Re-derive with: python3 tools/calibrate_straighten.py
CALIBRATION = (float(os.environ.get("CULLEDIT_STRAIGHTEN_CAL_A", "7.8732")),
               float(os.environ.get("CULLEDIT_STRAIGHTEN_CAL_B", "-1.3597")))


def calibrate(raw: float) -> float:
    """Map a raw agreement score to the probability the correction is correct."""
    import math as _m
    a, b = CALIBRATION
    return 1.0 / (1.0 + _m.exp(-(a * raw + b)))


def _env_f(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass
class StraightenSettings:
    """Everything the user can tune from the Settings panel."""

    enabled: bool = True

    # A rotation is only applied when the fused confidence clears this bar. High by
    # design: a wrong rotation is worse than no rotation, because every rotation
    # costs a crop.
    confidence_threshold: float = field(
        default_factory=lambda: _env_f("CULLEDIT_STRAIGHTEN_CONF", 0.80))

    # Hard limit on the correction, in degrees.
    max_rotation: float = field(
        default_factory=lambda: _env_f("CULLEDIT_STRAIGHTEN_MAX_DEG", 15.0))
    # Beyond `max_rotation` we only go if confidence is near-certain.
    high_confidence: float = field(
        default_factory=lambda: _env_f("CULLEDIT_STRAIGHTEN_HIGH_CONF", 0.95))
    # Rotations smaller than this are invisible and not worth the crop they cost.
    min_rotation: float = field(
        default_factory=lambda: _env_f("CULLEDIT_STRAIGHTEN_MIN_DEG", 0.4))

    auto_crop: bool = True                 # trim the corners a rotation exposes
    protect_subject: bool = True           # never crop into a detected face

    # Scene priorities — nudge the fusion toward one family of cues. 1.0 = neutral.
    portrait_priority: float = 1.0
    architecture_priority: float = 1.0
    landscape_priority: float = 1.0

    device: str = "auto"                   # auto | gpu | cpu
    use_pose: bool = True                  # MediaPipe Pose (skipped when unavailable)
    debug: bool = False                    # render the diagnostic overlay
    # Report calibrated probabilities rather than the raw agreement score. Off only
    # for the calibration script itself, which needs the raw score to fit against.
    calibrate: bool = True

    # Analysis resolution. Lines are scale-invariant, so we downscale for speed —
    # 900px keeps LSD accurate while costing ~28 ms/image.
    work_px: int = 900

    weights: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_WEIGHTS.items()})

    def weights_for(self, scene: str) -> Dict[str, float]:
        """Weights for `scene`, with the user's priority multipliers folded in."""
        w = dict(self.weights.get(scene, self.weights[UNKNOWN]))
        if self.portrait_priority != 1.0:
            for k in ("face", "pose"):
                w[k] = w.get(k, 0.0) * self.portrait_priority
        if self.architecture_priority != 1.0:
            for k in ("lines", "vp"):
                w[k] = w.get(k, 0.0) * self.architecture_priority
        if self.landscape_priority != 1.0:
            w["vp"] = w.get("vp", 0.0) * self.landscape_priority
        return w

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "StraightenSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k) and v is not None:
                setattr(s, k, v)
        s.confidence_threshold = min(1.0, max(0.0, float(s.confidence_threshold)))
        s.max_rotation = min(45.0, max(0.0, float(s.max_rotation)))
        return s

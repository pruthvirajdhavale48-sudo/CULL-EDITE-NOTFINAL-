"""Tunable settings for the composition-aware crop engine.

Every scoring weight, every reject rule, and every scene's headroom target lives here — no
magic numbers in the engine. Change taste without touching logic.

Scene-adaptive by design: a bride portrait wants generous headroom and the dress kept; a
group photo wants everyone inside with equal margins and nothing tight. So weights and
targets are keyed by scene, with a neutral default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict

# Scene types the crop rules adapt to (a subset of, and compatible with, straighten.SCENES).
PORTRAIT = "portrait"
COUPLE = "couple"
GROUP = "group"
DETAIL = "detail"
SCENE_DEFAULT = "default"


def _f(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Weights:
    """Positive contributions to a crop's score (0..1 each, summed then normalised)."""
    subject_coverage: float = 1.0     # how much of the subject/saliency the crop keeps
    face_thirds: float = 1.2          # eye-line sitting on the upper-third line
    headroom: float = 0.9             # natural space above the head, not too much/little
    horizontal_balance: float = 0.7   # subject balanced left/right (or on a thirds line)
    edge_safety: float = 1.1          # nothing important hard against the crop edge
    saliency_center: float = 0.5      # visual weight near the thirds power-points
    tightness: float = 0.4            # not zoomed absurdly far in or out for the scene


@dataclass
class CropSettings:
    enabled: bool = True

    # Analysis resolution — the preview is downscaled to this long edge for detection.
    work_px: int = 1024

    # MODNet person matte. It's the most precise "don't cut the dress/veil" signal, but it
    # costs ~450 ms/image — the whole difference between 6 min and 58 min on a 5,000-photo
    # gallery. OFF by default: faces (the hard-reject gate) + gradient saliency already keep
    # the crop safe and composed. Turn ON for bride-portrait-heavy work where dress framing
    # is worth the time.
    use_matte: bool = False

    # FAILSAFE (spec #17): if the best candidate scores below this, DON'T crop — return the
    # frame as shot. Expressed 0..1 (0.90 in the spec's 0..100 terms). Better no crop than a
    # mediocre one.
    min_accept_score: float = _f("CULLEDIT_CROP_MIN_SCORE", 0.62)

    # How many candidate crops to generate per axis of variation (position x zoom). The
    # total is roughly (2*pos_steps+1)^2 * zoom_steps — kept modest for speed; the spec's
    # "100-300" is the upper end, reachable by raising these.
    pos_steps: int = 3
    zoom_steps: int = 5
    zoom_min: float = 0.62            # tightest crop = 62% of the frame's limiting dim
    zoom_max: float = 1.0            # loosest = the whole frame (at target ratio)

    # SMART SAFE ZONE (spec #11): breathing room kept around the subject, as a fraction of
    # the crop's short edge. A face/hand inside this band of the edge counts as "unsafe".
    safe_margin: float = 0.05

    # Where the eyes should sit vertically in a portrait (fraction from the top). The
    # classic upper-third.
    eye_line_target: float = 0.36

    # Per-scene headroom target (space above the head as a fraction of face height) and a
    # zoom bias (portraits crop tighter, groups looser). Everything falls back to default.
    headroom_target: Dict[str, float] = field(default_factory=lambda: {
        PORTRAIT: 0.9, COUPLE: 0.7, GROUP: 0.5, SCENE_DEFAULT: 0.7,
    })
    scene_zoom_bias: Dict[str, float] = field(default_factory=lambda: {
        PORTRAIT: 0.9, COUPLE: 1.0, GROUP: 1.15, DETAIL: 0.8, SCENE_DEFAULT: 1.0,
    })

    weights: Weights = field(default_factory=Weights)

    # GALLERY CONSISTENCY (spec #15): within one run, pull each crop's zoom toward the
    # gallery median for its scene, so no frame comes out much tighter than its neighbours.
    # 0 = ignore, 1 = force the median. A gentle default.
    consistency: float = _f("CULLEDIT_CROP_CONSISTENCY", 0.35)

    debug: bool = False

    @classmethod
    def from_dict(cls, d) -> "CropSettings":
        s = cls()
        for k, v in (d or {}).items():
            if k == "weights" and isinstance(v, dict):
                for wk, wv in v.items():
                    if hasattr(s.weights, wk) and wv is not None:
                        setattr(s.weights, wk, float(wv))
            elif hasattr(s, k) and v is not None:
                setattr(s, k, v)
        return s

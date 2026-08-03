"""How much to pull down, and what kind of highlight this is.

The strength ladder is the one specified for this feature:

    small   Exposure -0.20
    medium  Exposure -0.50
    strong  Exposure -1.00

    Highlights   -30 .. -100
    Whites       -10 ..  -80

Severity drives all three together, so a barely-hot sky gets a whisper and a blown window
gets the full pull. Exposure moves in steps because those three values are the specified
contract; Highlights and Whites interpolate continuously inside their ranges, which is
what keeps the result from banding as severity crosses a step boundary.

Classification exists because the mask we hand Lightroom depends on WHAT is blown, not
just how badly — a blown sky becomes Lightroom's own Sky mask, a blown window becomes a
shape. See lrmask.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .analyze import Region

SKY = "sky"
WINDOW = "window"
BACKGROUND = "background"
SKIN = "skin"
DRESS = "dress"
OTHER = "highlight"

# Exposure steps, in EV. These are the contract — do not smooth them away.
EXPOSURE_SMALL = -0.20
EXPOSURE_MEDIUM = -0.50
EXPOSURE_STRONG = -1.00

# Severity boundaries between the three steps.
T_MEDIUM = 0.45
T_STRONG = 0.72

HIGHLIGHTS_MIN, HIGHLIGHTS_MAX = -30.0, -100.0
WHITES_MIN, WHITES_MAX = -10.0, -80.0

# A region this much protected (skin/dress/person) is not ours to touch.
PROTECTED_VETO = 0.60
# Sky lives at the top of the frame and is desaturated when blown.
SKY_MAX_CY = 0.55
SKY_MAX_SAT = 0.35


@dataclass
class Strength:
    exposure: float          # EV
    highlights: float        # -100..0
    whites: float            # -100..0
    tier: str                # small | medium | strong


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def strength_for(severity: float) -> Strength:
    """Severity (0..1) -> the three Basic-panel amounts."""
    s = max(0.0, min(1.0, severity))

    if s >= T_STRONG:
        exposure, tier = EXPOSURE_STRONG, "strong"
    elif s >= T_MEDIUM:
        exposure, tier = EXPOSURE_MEDIUM, "medium"
    else:
        exposure, tier = EXPOSURE_SMALL, "small"

    # Highlights and Whites ramp CONTINUOUSLY across the whole severity range, so two
    # photos either side of a step boundary don't come out visibly different.
    highlights = _lerp(HIGHLIGHTS_MIN, HIGHLIGHTS_MAX, s)
    whites = _lerp(WHITES_MIN, WHITES_MAX, s)

    return Strength(exposure=round(exposure, 2),
                    highlights=round(highlights, 1),
                    whites=round(whites, 1),
                    tier=tier)


def classify(region: "Region", protection: np.ndarray, shape) -> str:
    """What kind of blown thing is this?"""
    H, W = shape
    prot = float(protection[region.mask].mean()) if protection.size else 0.0
    region.protected_frac = prot

    if prot >= PROTECTED_VETO:
        # It's a person. Which part decides only how we explain ourselves.
        return SKIN if region.mean_sat > 0.15 else DRESS

    cx, cy = region.centroid
    top, _, _, bottom = region.bbox

    # Sky: sits high in the frame, desaturated, and large. A blown sky is the single most
    # common wedding highlight and Lightroom can segment it natively.
    if (cy < SKY_MAX_CY and top < 0.25 and region.mean_sat < SKY_MAX_SAT
            and region.area_frac > 0.03):
        return SKY

    # Window: a bright, hard-edged, compact hot spot in an interior. Strongly clipped and
    # not touching the top of the frame the way a sky does.
    if region.clipped_frac > 0.25 and region.area_frac < 0.25:
        return WINDOW

    if region.area_frac >= 0.25:
        return BACKGROUND

    return OTHER

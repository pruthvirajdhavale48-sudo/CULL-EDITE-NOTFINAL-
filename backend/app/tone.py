"""Content-aware auto-tone: what THIS photo needs, measured from THIS photo.

The style model learns a *style* — "this photographer likes +12 contrast". What it
cannot do is react to the frame in front of it, and on the shipped model it does not
even try: its weights for highlights, shadows and whites are all exactly zero, so every
photo came out with identical tone. A backlit shot against a window and a flat indoor
group shot were handed the same numbers.

This module supplies the missing half. It reads the luminance histogram of the preview
and asks the questions a photographer asks at the Tone panel:

    Is the sky blown?        -> recover highlights
    Are the shadows crushed? -> lift shadows
    Does it reach true white / true black, or is it flat and grey?
                             -> set whites / blacks
    Is the tonal range compressed?
                             -> add contrast

Everything here is a CORRECTION, not an absolute setting: a well-exposed frame gets
~0 and is left alone. That is what lets it sit on top of a preset — the preset owns the
look ("highlights -66"), and this nudges it per photo (blown sky -> -80, nothing to
recover -> -55). A correction of zero means the preset passes through untouched.

Corrections are bounded (`MAX_*`) because this is a refinement, not a rescue: a photo
that needs 90 points of shadow lift has an exposure problem, and exposure is handled
upstream.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Dict, Optional

import numpy as np

log = logging.getLogger("cullandedit.tone")

# --- What a well-toned photo looks like, in 0-255 luminance ----------------------
# The brightest real detail should approach, but not hit, white.
TARGET_WHITE = 246.0
# The darkest real detail should approach, but not hit, black.
TARGET_BLACK = 8.0
# Percentiles used to find "the brightest/darkest real detail" while ignoring the few
# specular pixels (a candle flame, a sequin) that legitimately clip.
P_HIGH = 99.0
P_LOW = 1.0
# A pixel above this is blown; below this it is crushed.
CLIP_HIGH = 250.0
CLIP_LOW = 5.0
# --- Contrast owns the MIDTONES, and only the midtones -------------------------
# This used to be measured on the full spread (p95 - p5) — the exact range Whites and
# Blacks already control. So a flat frame was hit three times for one problem: Whites
# pushed the top up, Blacks pulled the bottom down (both widening the spread), and
# Contrast piled on for the same "it's flat" reading. Triple-counted, a subtle photo
# came out harsh, and contrast correlated -1.00 with spread — a pure restatement of the
# endpoints rather than an opinion of its own.
#
# The midtone slope (p75 - p25) is what Contrast actually moves and what Whites/Blacks
# leave alone, so measuring there makes the four sliders independent. The target is the
# MEDIAN of 700 real previews from the photographer's own catalogs (p25 68, p75 109) —
# a typical frame reads ~0 and only genuinely flat or harsh ones are corrected.
P_MID_LOW = 25.0
P_MID_HIGH = 75.0
TARGET_MID_SLOPE = 86.0
TOL_MID_SLOPE = 15.0       # inside this, the midtones are healthy — leave them alone

# --- Where the shadow and highlight REGIONS should sit ---------------------------
# Clipping alone is not enough, and this is the gap the photographer hit: a photo that is
# simply DARK has nothing crushed at 0 and nothing blown at 255, so a clipping-only rule
# finds nothing wrong and leaves the Shadows slider at zero. It still needs lifting.
#
# So the shadow and highlight regions are also judged on WHERE THEY SIT. p20 is the body of
# the shadows; p90 the body of the highlights. A dim reception frame with p20 at 25 gets a
# real shadow lift even though not a single pixel is crushed.
#
# Both targets are the MEDIAN of 700 real previews from the photographer's own catalogs,
# so a typical frame reads ~0 and passes through untouched. TARGET_SHADOW was 62 against
# a real median p20 of 52, which is not a per-photo decision at all — it was a blanket
# +5 shadow lift on every photo in the shoot, bright ones included.
P_SHADOW = 20.0
P_HIGHLIGHT = 90.0
TARGET_SHADOW = 52.0       # where the shadow body sits in a real frame (corpus median)
TARGET_HIGHLIGHT = 200.0   # ...and the highlight body (corpus median 197)
# Slack around the shadow/highlight body before anything is corrected. Small on purpose:
# the blanket-lift bug is fixed by the TARGET being the corpus median (a typical frame is
# already at the target, so it earns nothing), not by a wide dead zone. This only ignores
# deviation too small to see — 8/255 is ~3% luminance.
# Kept at 8 deliberately. Narrowing it was tried (2026-07-19) to get more per-photo
# variation, but MEASURED it barely moved the spread — the variation comes from the
# BIDIRECTIONAL highlights/shadows below, not from the dead zone — while it DID start
# lifting Shadows on a uniformly dark frame, which is an EXPOSURE problem and the exact
# blanket-lift bug this target was calibrated to kill. Principle beats a knob. Env-tunable.
TOL_REGION = float(os.environ.get("CULLEDIT_TONE_TOL_REGION", "8"))
# ...and around the endpoints. Real p99 median is 244 (target 246) and p1 median 13
# (target 8), so both are already close; the tolerance stops normal sensor variation
# from earning a correction.
TOL_ENDPOINT = float(os.environ.get("CULLEDIT_TONE_TOL_ENDPOINT", "8"))

# Lightroom slider units per unit of luminance error. Derived from the sliders' actual
# strength: Whites/Blacks move the endpoints roughly a third of a level per point.
WHITES_GAIN = 0.55
BLACKS_GAIN = 0.55
HIGHLIGHT_GAIN = 1.30      # per % of blown pixels
SHADOW_GAIN = 1.30         # per % of crushed pixels
SHADOW_LEVEL_GAIN = 0.55   # per unit the shadow body sits below where it should
HIGHLIGHT_LEVEL_GAIN = 0.55  # per unit the highlight body sits above where it should
CONTRAST_GAIN = 0.55       # per unit of missing MIDTONE slope

# Bounds. This refines; it does not rescue.
MAX_HIGHLIGHTS = float(os.environ.get("CULLEDIT_TONE_MAX_HIGHLIGHTS", "45"))
MAX_SHADOWS = float(os.environ.get("CULLEDIT_TONE_MAX_SHADOWS", "45"))
MAX_WHITES = float(os.environ.get("CULLEDIT_TONE_MAX_WHITES", "35"))
MAX_BLACKS = float(os.environ.get("CULLEDIT_TONE_MAX_BLACKS", "35"))
MAX_CONTRAST = float(os.environ.get("CULLEDIT_TONE_MAX_CONTRAST", "25"))

TONE_KEYS = ("contrast", "highlights", "shadows", "whites", "blacks")

_NEUTRAL: Dict[str, float] = {k: 0.0 for k in TONE_KEYS}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _deadzone(err: float, tol: float) -> float:
    """The part of an error worth correcting.

    A photo whose highlights sit 3 points off ideal does not need the Highlights slider
    moved; sensor and scene variation put every frame a little off. Only the error BEYOND
    the tolerance is real, and it enters continuously from zero (no step at the edge of
    the dead zone), so two similar photos never get wildly different numbers.
    """
    if abs(err) <= tol:
        return 0.0
    return (abs(err) - tol) * (1.0 if err > 0 else -1.0)


def _soft(v: float, limit: float) -> float:
    """Squash into (-limit, limit) without ever flattening two photos onto one number.

    A hard clamp is what made distinct photos come out identically toned: everything past
    the bound collapsed onto exactly MAX, so a blown-window backlit frame and a merely
    bright one were both handed highlights -45. tanh is strictly monotonic, so a worse
    photo ALWAYS gets a stronger correction than a bad one — it just approaches the bound
    instead of hitting it. Near zero it is linear, so normal photos are unaffected.
    """
    if limit <= 0:
        return 0.0
    return limit * math.tanh(v / limit)


def _luma(preview_path: str) -> Optional[np.ndarray]:
    try:
        from PIL import Image
        with Image.open(preview_path) as im:
            # Small is fine: we want the histogram, not the detail. This keeps the pass
            # to a couple of milliseconds on a 5,000-image gallery.
            im.draft("L", (512, 512))
            g = im.convert("L")
            g.thumbnail((512, 512))
            return np.asarray(g, dtype=np.float32)
    except Exception as e:
        log.debug("auto-tone could not read %s: %s", preview_path, e)
        return None


def auto_tone(preview_path: Optional[str]) -> Dict[str, float]:
    """Per-photo tone CORRECTIONS, in Lightroom slider units.

    Returns zeros for a photo that is already well toned (and for an unreadable one),
    so callers can add these to any base — a preset, the model's learned style, or
    nothing at all — and a healthy photo passes through unchanged.
    """
    if not preview_path:
        return dict(_NEUTRAL)
    y = _luma(preview_path)
    if y is None or y.size == 0:
        return dict(_NEUTRAL)

    p1, p20, p25, p50, p75, p90, p99 = np.percentile(
        y, [P_LOW, P_SHADOW, P_MID_LOW, 50.0, P_MID_HIGH, P_HIGHLIGHT, P_HIGH])
    blown = float((y >= CLIP_HIGH).mean()) * 100.0        # % of frame
    crushed = float((y <= CLIP_LOW).mean()) * 100.0

    out: Dict[str, float] = {}

    # --- Highlights: recover what's blown, AND pull back a hot highlight region ----
    # Two reasons to pull highlights down, and a photo can have either without the other:
    #   clipped   pixels actually at 255 — data is gone
    #   hot       nothing clipped, but the whole highlight region sits too bright
    # The stronger of the two wins, so a blown window and a merely-bright frame are both
    # handled without double-counting when a photo has both.
    # BIDIRECTIONAL (2026-07-19): it used to be clamped to <=0, so it could only ever
    # recover a blown frame and every normal photo got the same 0 — "don't copy the same
    # setting". A highlight region sitting BELOW target is dull and earns a push UP, just as
    # a hot one earns a pull down. Clipping still always pulls down and wins when present.
    from_clipping = -blown * HIGHLIGHT_GAIN
    from_level = -_deadzone(float(p90) - TARGET_HIGHLIGHT, TOL_REGION) * HIGHLIGHT_LEVEL_GAIN
    out["highlights"] = _soft(min(from_clipping, from_level) if blown > 0 else from_level,
                              MAX_HIGHLIGHTS)

    # --- Shadows: lift what's crushed, AND lift a shadow region that's just DARK ---
    # The gap that left dark photos untouched: a dim frame has nothing crushed at 0, so a
    # clipping-only rule sees no problem and leaves Shadows at zero. Judging WHERE the
    # shadow body sits fixes that — p20 at 25 in a dim reception frame earns a real lift.
    # BIDIRECTIONAL for the same reason as highlights: clamped to >=0 it could only lift a
    # crushed frame, so a normal photo always got 0. A shadow body sitting ABOVE target is
    # already open/flat and earns a pull DOWN; crushing still lifts and wins when present.
    from_crushing = crushed * SHADOW_GAIN
    from_darkness = _deadzone(TARGET_SHADOW - float(p20), TOL_REGION) * SHADOW_LEVEL_GAIN
    out["shadows"] = _soft(max(from_crushing, from_darkness) if crushed > 0 else from_darkness,
                           MAX_SHADOWS)

    # --- Whites / Blacks: set the endpoints ---------------------------------------
    # A photo whose brightest detail sits at 200 is flat and grey; push it to white.
    # One already at 255 is clipping; pull it back. Same logic, mirrored, for blacks.
    out["whites"] = _soft(_deadzone(TARGET_WHITE - float(p99), TOL_ENDPOINT) * WHITES_GAIN,
                          MAX_WHITES)
    out["blacks"] = _soft(_deadzone(TARGET_BLACK - float(p1), TOL_ENDPOINT) * BLACKS_GAIN,
                          MAX_BLACKS)

    # --- Contrast: are the MIDTONES compressed? -----------------------------------
    # Measured on the midtone slope only (p75 - p25), NOT the full spread — the endpoints
    # belong to Whites/Blacks, and reading them here meant one flat photo was corrected
    # three times over. A hazy frame with mushy midtones gets real contrast; a frame that
    # is merely dim (but with healthy midtone separation) does not, because that is an
    # exposure problem and exposure is handled upstream.
    mid_slope = float(p75 - p25)
    out["contrast"] = _soft(
        _deadzone(TARGET_MID_SLOPE - mid_slope, TOL_MID_SLOPE) * CONTRAST_GAIN,
        MAX_CONTRAST)

    return {k: round(v, 2) for k, v in out.items()}

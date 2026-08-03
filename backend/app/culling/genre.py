"""Shoot GENRE — declared by the photographer before a run, not guessed per photo.

Why declared and not classified: measured on 120 real frames from this photographer's
catalogs, a zero-shot 19-class scene classifier put **63% into 'event'** and 76% into
'event'+'wedding' (two synonyms), and 9 of the 19 classes never fired at all. It would
spend a model pass to rediscover something the photographer already knows for certain,
once per shoot. Asking is free, instant, and 100% accurate.

Why it MATTERS — measured, not theoretical. The gate was tuned for weddings:

    _exposure_ok: frac_blown < 0.35 and frac_black < 0.45

A night sky is **97.9% black** and a concert **72.5%** — both fail, so today every astro
frame and most concert frames are HARD REJECTED as "Exposure destroyed" *before any
scoring runs*. `_tone_quality` compounds it: `(1 - crushed*4)` zeroes at 25% crushed, and
tone carries 0.26 of a no-face frame's aesthetic, so a night frame that survives the gate
still ranks last in its shoot. Both treat DARKNESS AS DAMAGE; for these genres darkness
is the subject.

A profile therefore carries only the knobs that are demonstrably wrong when the genre
changes. It is deliberately NOT a place to add a knob per genre "because we can" — every
field here has to earn itself with a frame that is culled wrongly without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class GenreProfile:
    key: str
    label: str

    # --- the hard gate ---------------------------------------------------------
    # These replaced max_black / max_blown, which counted clipped pixels. Counting
    # clipping is a test for CONTRAST, not for a destroyed exposure: measured on a real
    # 5,715-frame wedding it binned 374 good photos (median 51% of the frame in ordinary
    # mid-tones) for having a bright sky or a dark background. See detectors._exposure_ok.
    #
    # Share of the frame that must sit in the usable tonal range for the frame to be a
    # photograph at all. Below this we fall through to the detail check.
    min_usable: float = 0.05
    # ...and if almost nothing is usable, the pixels must still VARY. A flat void
    # (lens cap, total whiteout) has no structure; a star field or a lit stage does.
    min_detail: float = 8.0

    # --- what the subject IS ---------------------------------------------------
    # False => a frame with no face is normal, never a defect, and is scored on the
    # subject/object instead (landscape, macro, product, food, astro...).
    expect_faces: bool = True
    # False => never reject for shut eyes. There are no eyes to judge on a building,
    # and an animal's blink is not the same signal as a bride's.
    judge_eyes: bool = True

    # --- darkness / motion are the POINT, not a fault --------------------------
    # True => don't let crushed blacks drag the tone score down; the frame is meant
    # to be dark.
    dark_scene: bool = False
    # True => motion blur may be deliberate (panning, long exposure, dance), so the
    # blur gate must not treat softness as an automatic mistake.
    allow_motion: bool = False


# The list the photographer picks from, in the order they asked for it.
_P = GenreProfile
PROFILES: Dict[str, GenreProfile] = {p.key: p for p in (
    _P("portrait", "Portrait"),
    _P("landscape", "Landscape", expect_faces=False, judge_eyes=False),
    _P("architecture", "Architecture", expect_faces=False, judge_eyes=False),
    _P("wedding", "Wedding"),
    _P("fashion", "Fashion"),
    # Peak action beats sharpness; panning blur is the craft, not a miss.
    _P("sports", "Sports", judge_eyes=False, allow_motion=True),
    # No human faces, and an animal's eye blink must not bin the frame.
    _P("wildlife", "Wildlife", expect_faces=False, judge_eyes=False),
    # The whole frame outside a few mm IS bokeh — that's the genre, not a defect.
    _P("macro", "Macro", expect_faces=False, judge_eyes=False),
    _P("food", "Food", expect_faces=False, judge_eyes=False),
    _P("product", "Product", expect_faces=False, judge_eyes=False),
    _P("street", "Street", judge_eyes=False, allow_motion=True),
    _P("travel", "Travel", expect_faces=False, judge_eyes=False),
    # Dark by design: faint detail is the subject, so accept far less of it.
    _P("night", "Night", expect_faces=False, judge_eyes=False,
       min_usable=0.01, min_detail=4.0, dark_scene=True, allow_motion=True),
    # The extreme case: a real sky is ~98% black and its stars are a few hundred pixels.
    _P("astro", "Astrophotography", expect_faces=False, judge_eyes=False,
       min_usable=0.002, min_detail=2.0, dark_scene=True, allow_motion=True),
    # Interiors: blown windows are normal — now handled by the gate for every genre.
    _P("real_estate", "Real Estate", expect_faces=False, judge_eyes=False),
    _P("drone", "Drone", expect_faces=False, judge_eyes=False),
    _P("event", "Event"),
    # Dark venue + stage lighting + movement — all three at once.
    _P("concert", "Concert", judge_eyes=False, min_usable=0.02, min_detail=4.0,
       dark_scene=True, allow_motion=True),
    _P("documentary", "Documentary", judge_eyes=False, allow_motion=True),
)}

DEFAULT = "wedding"


def get(key: Optional[str]) -> GenreProfile:
    """Profile for `key`, falling back to the wedding default. Never raises — an
    unknown genre from an older client must not break a cull."""
    if not key:
        return PROFILES[DEFAULT]
    return PROFILES.get(str(key).strip().lower().replace(" ", "_"), PROFILES[DEFAULT])


def choices() -> list:
    """[{key,label}] for the UI selector."""
    return [{"key": p.key, "label": p.label} for p in PROFILES.values()]

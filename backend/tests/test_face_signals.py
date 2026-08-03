"""Both face detectors must produce the SAME live signals.

The regression this guards: `analyze_frame` prefers InsightFace and falls back to YuNet,
and the two branches had drifted. YuNet's did the real work (eye openness, smile,
area_frac from landmarks); InsightFace's hardcoded `eyes_open=None, expression=0.6` and
never set area_frac at all — it even extracted `kps` and threw them away.

That was harmless only while InsightFace was NOT installed. The moment it was, its branch
won on **88% of frames** (53/60 measured) and eye_score / expression / face_prominence
became constants (0.5 / 0.5 / 0.0) on every photo with a face — freezing 0.24 + 0.14 +
0.06 = **44% of the culling score**, and making the Detect Closed Eyes and Face Detection
sliders do nothing. Installing a library silently disabled half the engine.

Both branches now go through `_build_face`, so they cannot diverge again.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.culling.detectors import FaceObs, _build_face
from app.culling.genre import get as genre_get
from app.culling.options import CullOptions


def _face_gray(w=400, h=400, eye_open=True):
    """A crude face: light skin, dark eyes, a mouth. Enough for the landmark maths."""
    rng = np.random.default_rng(0)
    g = np.full((h, w), 190.0, np.float32) + rng.normal(0, 3, (h, w))
    if eye_open:                                  # tall dark iris blobs
        g[150:186, 110:146] = 35.0
        g[150:186, 254:290] = 35.0
    else:                                         # thin lash lines
        g[166:170, 110:146] = 60.0
        g[166:170, 254:290] = 60.0
    g[290:310, 160:240] = 90.0                    # mouth
    return g.clip(0, 255).astype(np.float32)


# landmarks: eye, eye, nose, mouth, mouth  (flat 10)
_LM = np.array([128, 168, 272, 168, 200, 240, 168, 300, 232, 300], dtype=np.float32)


def _opts(**kw):
    return CullOptions.from_dict({"closed_eyes": 50, "faces": 50, **kw})


def test_build_face_produces_live_signals_from_landmarks():
    g = _face_gray()
    f = _build_face((60, 100, 280, 240), _LM, g, g, "", float(g.size), _opts(),
                    genre_get("wedding"))
    assert isinstance(f, FaceObs)
    assert f.area_frac > 0.0, "area_frac drives face_prominence — 0.0 was the InsightFace bug"
    assert f.eye_score != 0.5, "eye_score stuck at the 0.5 'unknown' default"
    assert f.expression != 0.5, "expression stuck at the neutral default"
    assert f.eyes_open is not None


def test_a_face_with_no_landmarks_degrades_to_unknown_never_to_a_blink():
    """InsightFace can return a box with kps=None. Unknown must never read as shut —
    inventing a blink costs the photographer a keeper."""
    g = _face_gray()
    f = _build_face((60, 100, 280, 240), None, g, g, "", float(g.size), _opts(),
                    genre_get("wedding"))
    assert f.eyes_open is None
    assert f.eye_score == 0.5
    assert f.area_frac > 0.0, "area_frac must still be set — it needs no landmarks"


def test_a_face_too_small_to_resolve_eyes_reports_unknown():
    g = _face_gray()
    o = _opts(closed_eyes=0)          # min_eye_face_px = 90
    f = _build_face((60, 100, 40, 40), _LM, g, g, "", float(g.size), o, genre_get("wedding"))
    assert f.eyes_open is None, "eyes on a 40px face are noise — must not be judged"


def test_the_closed_eyes_toggle_is_honoured():
    g = _face_gray()
    f = _build_face((60, 100, 280, 240), _LM, g, g, "", float(g.size),
                    _opts(detect_closed_eyes=False), genre_get("wedding"))
    assert f.eyes_open is None and f.eye_score == 0.5


def test_the_genre_veto_is_honoured():
    """wildlife/architecture have judge_eyes=False — an animal's blink is not a bride's."""
    g = _face_gray()
    f = _build_face((60, 100, 280, 240), _LM, g, g, "", float(g.size), _opts(),
                    genre_get("wildlife"))
    assert f.eyes_open is None and f.eye_score == 0.5
    # ...but expression and prominence still work; only the EYES are vetoed.
    assert f.area_frac > 0.0 and f.expression != 0.5


def test_the_shut_threshold_keeps_headroom_over_sunglasses():
    """Calibration guard, from measuring 4,063 real faces across 1,200 previews.

    `_eye_openness` keys on CONTRAST (a tall dark iris = open; a flat lash line = shut),
    and sunglasses are low-contrast too — so they score low without being blinks:

        genuine blink (eyelid, skin-toned)   eye 0.135   patch mean  99.1
        sunglasses    (dark lens)            eye 0.395   patch mean  37.6

    The strictest `eye_shut_t` (closed_eyes=100) is 0.22, well BELOW the measured sunglasses
    floor (~0.395) AND below the downcast-candid band (~0.22–0.30, someone looking at a watch
    or a drink) — so neither a guest in shades nor a looking-down candid is rejected as "Eyes
    closed", while the real blink at 0.135 still fails. Pinned here: raising this bound starts
    binning sunglasses and downcast candids.

    (Deliberately NOT fixed with a brightness rule. Absolute brightness would separate a
    lens from an eyelid, but it would also make blink detection behave differently by
    skin tone and by exposure — a real bug traded for one that isn't happening.)
    """
    strictest = CullOptions.from_dict({"closed_eyes": 100}).eye_shut_t
    assert strictest <= 0.35, (
        f"eye_shut_t={strictest} is at/above the measured sunglasses floor (~0.395); "
        "guests in shades will be rejected as 'Eyes closed'")
    assert strictest > 0.135, "...but it must still catch a genuinely squeezed-shut eye"


def test_open_eyes_score_higher_than_shut_eyes():
    """The signal must have a direction, not merely vary."""
    o = _opts(closed_eyes=100)
    g_open, g_shut = _face_gray(eye_open=True), _face_gray(eye_open=False)
    openf = _build_face((60, 100, 280, 240), _LM, g_open, g_open, "",
                        float(g_open.size), o, genre_get("wedding"))
    shutf = _build_face((60, 100, 280, 240), _LM, g_shut, g_shut, "",
                        float(g_shut.size), o, genre_get("wedding"))
    assert openf.eye_score > shutf.eye_score, \
        f"open {openf.eye_score:.3f} must beat shut {shutf.eye_score:.3f}"

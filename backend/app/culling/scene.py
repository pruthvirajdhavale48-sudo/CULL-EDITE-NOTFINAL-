"""Stage 1 — coarse scene classification.

Deliberately ONLY the visually-separable categories. The photographer and I agreed to
STOP trying to infer wedding *moments* (Vows, Ring Exchange, Parents Crying, First Dance…)
from a single frame — an earlier 19-class taxonomy collapsed with 63% of photos landing in
a generic bucket, because those moments are defined by WHEN they happen, not what they look
like. Moment-level reasoning is deferred to a future temporal/sequence model (Stage 6) and,
today, to preference learning (Stage 5) — never to a fake single-image classifier.

What IS separable from one frame — and all this classifier claims — is the SHAPE of the
photo: how many faces, how big, how bright, how sharp. That is enough to pick a
category-specific ranking head (Stage 3), which is the whole point.

The classifier is rule-based over signals that ALREADY exist (face count/size, tone,
sharpness, intent). That is a feature, not a stopgap: it needs no model download, no heavy
inference, and is fully deterministic and testable. `classify_scene` is the single seam — a
learned classifier over DINOv2 embeddings can replace its body later WITHOUT changing any
caller (the modular contract).
"""
from __future__ import annotations

import enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .detectors import FrameSignals


class SceneCategory(str, enum.Enum):
    BRIDE_PORTRAIT = "bride_portrait"
    GROOM_PORTRAIT = "groom_portrait"
    COUPLE_PORTRAIT = "couple_portrait"
    FAMILY_GROUP = "family_group"
    LARGE_GROUP = "large_group"
    BRIDAL_PARTY = "bridal_party"
    DETAIL_SHOT = "detail_shot"
    VENUE_WIDE = "venue_wide"
    CEREMONY = "ceremony"
    RECEPTION = "reception"
    DANCE_FLOOR = "dance_floor"
    CANDID = "candid"
    CREATIVE_MOTION = "creative_motion"
    FOOD_DECOR = "food_decor"
    OTHER = "other"


# A single prominent face with UNKNOWN gender falls back to this proxy (both bride/groom
# map to the same single-subject head, so the label costs nothing in ranking). When
# InsightFace's genderage gives a gender, `_single_portrait` splits bride vs groom for real.
_PORTRAIT_PROXY = SceneCategory.BRIDE_PORTRAIT

# Categories the classifier does NOT emit yet, and the signal each is waiting on. Kept as
# documentation so it's obvious these are deferred, not forgotten:
#   BRIDAL_PARTY    -> attire/identity (vs LARGE_GROUP)
#   CEREMONY        -> venue/context (vs a candid/group)
#   RECEPTION       -> venue/context
#   FOOD_DECOR      -> object detection (YOLO) — a detail vs a plate of food
_DEFERRED = {
    SceneCategory.BRIDAL_PARTY, SceneCategory.CEREMONY,
    SceneCategory.RECEPTION, SceneCategory.FOOD_DECOR,
}


def _single_portrait(sig) -> SceneCategory:
    """Bride vs groom from the subject face's gender (InsightFace genderage). Unknown gender
    -> the un-gendered proxy. 'F' -> bride, 'M' -> groom."""
    faces = getattr(sig, "faces", None) or []
    subj = max(faces, key=lambda f: f.area_frac, default=None) if faces else None
    g = getattr(subj, "gender", None) if subj else None
    if g == "M":
        return SceneCategory.GROOM_PORTRAIT
    if g == "F":
        return SceneCategory.BRIDE_PORTRAIT
    return _PORTRAIT_PROXY

# Face-area fraction (subject face / frame) thresholds.
_CLOSEUP_AREA = 0.10      # a face filling >=10% of the frame => a portrait, not a candid
_TIGHT_AREA = 0.04        # smaller but still clearly a person-centric frame
_DARK_TONE = 0.35         # tone below this + motion => dance-floor / creative-motion regime
_MOTION_INTENTS = {"motion", "creative_motion", "action", "dance"}


def classify_scene(sig: "FrameSignals") -> SceneCategory:
    """Coarse category from existing signals only. Never raises; unknown -> OTHER.

    The RESULT drives which ranking head scores the frame and which frames it may be grouped
    with. Intentionally coarse — a wrong fine split (bride vs groom) mis-ranks; a
    coarse-but-right split (it's a single portrait) never does.
    """
    n = sig.n_faces if sig.n_faces else len(sig.faces)
    prominence = float(sig.face_prominence or 0.0)
    tone = float(sig.tone if sig.tone is not None else 0.5)
    intent = (sig.intent or "candid").lower()
    top_face_area = sig.faces[0].area_frac if sig.faces else 0.0

    # No faces: a thing/place. A close, sharp subject in bokeh is a DETAIL (ring, invite,
    # shoes); an everything-flat wide frame is the VENUE.
    if n == 0:
        if float(sig.subject_sharpness or 0.0) > 0.0 and prominence < 0.02:
            return SceneCategory.DETAIL_SHOT
        return SceneCategory.VENUE_WIDE

    # Creative-motion / dance floor FIRST — before portrait/group — so a dark blurry dance
    # frame is never sent to a portrait head that would reject it for softness.
    if tone < _DARK_TONE and intent in _MOTION_INTENTS:
        return SceneCategory.DANCE_FLOOR if n >= 3 else SceneCategory.CREATIVE_MOTION

    if n == 1:
        if prominence >= _CLOSEUP_AREA or top_face_area >= _CLOSEUP_AREA:
            return _single_portrait(sig)           # bride vs groom by gender, else proxy
        return SceneCategory.CANDID

    if n == 2:
        return SceneCategory.COUPLE_PORTRAIT if prominence >= _TIGHT_AREA else SceneCategory.CANDID

    if 3 <= n <= 6:
        return SceneCategory.FAMILY_GROUP
    return SceneCategory.LARGE_GROUP

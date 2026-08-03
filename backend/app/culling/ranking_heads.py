"""Stage 3 — category-specific ranking heads.

The core architectural idea the photographer asked for: a bride portrait is NOT scored like
a 20-person family group or a motion-blur reception frame. Each scene category (Stage 1)
gets its own head with its own weights, chosen by a registry. Adding a new head — or
swapping a rule head for a trained one — is a one-line registry change and touches NOTHING
else (the modular contract).

IMPORTANT — heads score ONLY on signals that exist today. The spec asked some heads to
weight "dress visibility", "suit", "skin quality", "beard", "background separation": those
need object detection / segmentation / gender that aren't wired yet. Rather than fake them,
each head declares its `pending_signals` so the gap is visible, and scores on what's real.
When YOLO / segmentation land, a head reads the new field and its weights are re-normalised —
no caller changes.

A head returns a 0..1 score used to RANK within a group. It NEVER rejects — rejection stays
the hard-defect gate's job (blink/blown/■), preserving the never-reject-a-keeper rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List

from .scene import SceneCategory

if TYPE_CHECKING:
    from .detectors import FrameSignals


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)


def _mean(xs: List[float], default: float = 0.5) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else default


# --------------------------------------------------------------------------- #
# Head signals derived from FrameSignals (kept here so heads read one clean surface).
# --------------------------------------------------------------------------- #
def _subject_face(sig: "FrameSignals"):
    """The most prominent face, or None."""
    return max(sig.faces, key=lambda f: f.area_frac, default=None) if sig.faces else None


def _all_eyes_open(sig: "FrameSignals") -> float:
    """1.0 when every judgeable face has open eyes, dropping toward 0 as any subject blinks.
    Only faces we could actually see (eyes_open is not None) count."""
    judged = [f.eye_score for f in sig.faces if f.eyes_open is not None]
    return min(judged) if judged else 0.5


def _good_spacing(sig: "FrameSignals") -> float:
    """1.0 when the group's faces don't occlude each other, dropping as faces overlap. A
    clean row of faces beats a clump where heads are stacked in front of each other."""
    faces = getattr(sig, "faces", None) or []
    if len(faces) < 2:
        return 1.0
    boxes = [f.box for f in faces]
    pairs = 0
    overlaps = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            pairs += 1
            ax, ay, aw, ah = boxes[i]
            bx, by, bw, bh = boxes[j]
            ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            iy = max(0, min(ay + ah, by + bh) - max(ay, by))
            inter = ix * iy
            smaller = max(1.0, min(aw * ah, bw * bh))
            if inter / smaller > 0.15:            # >15% of the smaller face is occluded
                overlaps += 1
    return _clamp01(1.0 - overlaps / pairs) if pairs else 1.0


def _face_sharpness_uniformity(sig: "FrameSignals") -> float:
    """1.0 when faces are equally sharp; lower when some are soft — the family-group problem
    (front row tack-sharp, back row missed)."""
    s = [f.sharpness for f in sig.faces if f.sharpness is not None]
    if len(s) < 2:
        return 1.0
    lo, hi = min(s), max(s)
    return _clamp01(lo / hi) if hi > 1e-6 else 1.0


# --------------------------------------------------------------------------- #
# Head interface
# --------------------------------------------------------------------------- #
@dataclass
class RankingHead:
    """A named scorer for one scene category.

    `weights` maps a component name to its weight; `components` maps the same names to
    functions of FrameSignals returning 0..1. score() is the weighted, re-normalised mean —
    so a head that lists a component it can't yet compute (it's in `pending_signals`) simply
    omits it and the remaining weights renormalise. No fake numbers, no caller change.
    """
    name: str
    weights: Dict[str, float]
    components: Dict[str, Callable[["FrameSignals"], float]]
    pending_signals: List[str] = field(default_factory=list)

    def score(self, sig: "FrameSignals") -> float:
        num = 0.0
        den = 0.0
        for key, w in self.weights.items():
            fn = self.components.get(key)
            if fn is None:        # a pending signal: not yet computable, skip (renormalises)
                continue
            num += w * _clamp01(fn(sig))
            den += w
        return _clamp01(num / den) if den > 1e-9 else 0.5


# --------------------------------------------------------------------------- #
# Concrete heads. Weights are the photographer's stated priorities, restricted to
# components we can honestly compute; the rest are declared pending.
# --------------------------------------------------------------------------- #
def _eye_sharpness(sig):        # proxy: subject face sharpness (per-EYE sharpness is a #4 signal)
    f = _subject_face(sig)
    return _clamp01((f.sharpness if f else sig.sharpness) or 0.0)


def _expression(sig):
    f = _subject_face(sig)
    return f.expression if f else sig.expression


def _eyes_open_subject(sig):
    return 0.0 if sig.blink_flag else _clamp01(sig.eye_score)


def _composition(sig):
    return _clamp01(sig.composition)


def _exposure(sig):
    return _clamp01(sig.tone)


def _prominence(sig):
    return _clamp01(sig.face_prominence)


def _not_cropped(sig):
    """1.0 when no PROMINENT subject face is cut off by a frame edge, dropping toward 0 as
    a subject-sized face is cropped. A cropped guest in the far background must not sink a
    group shot, so only faces at least half the biggest one count."""
    faces = getattr(sig, "faces", None) or []
    if not faces:
        return 1.0
    biggest = max((f.area_frac for f in faces), default=0.0)
    subjects = [f for f in faces if f.area_frac >= max(biggest * 0.5, 1e-6)]
    if not subjects:
        return 1.0
    cropped = sum(1 for f in subjects if getattr(f, "cropped", False))
    return _clamp01(1.0 - cropped / len(subjects))


def _detail_sharpness(sig):
    return _clamp01(sig.subject_sharpness or sig.sharpness or 0.0)


def _creative_lighting(sig):
    # A deliberate look (low/high-key, backlit, silhouette, directional motion) — set by
    # creative_intent.detect() during frame analysis. Rewards craft in the reception head.
    return _clamp01(getattr(sig, "creative_score", 0.0))


def _face_angle(sig):
    """Frontality of the subject face (1 = facing camera). A profile is valid, so this is a
    light preference, not a gate — the subject face's own frontality, or neutral if unknown."""
    f = _subject_face(sig)
    return _clamp01(getattr(f, "frontality", 0.5)) if f else 0.5


def _background_separation(sig):
    """How cleanly the subject stands out from a soft background — set by detectors only in
    THOROUGH mode (MODNet matte); a neutral 0.5 otherwise, so the head is unaffected when
    thorough is off (its weight re-normalises around a flat 0.5)."""
    return _clamp01(getattr(sig, "background_separation", 0.5))


def _single_subject_head(name: str) -> RankingHead:
    return RankingHead(
        name=name,
        weights={"eye_sharpness": 0.28, "expression": 0.22, "composition": 0.16,
                 "exposure": 0.14, "prominence": 0.12, "face_angle": 0.08,
                 # pending, weight reserved so re-normalisation is a no-op when they land:
                 "skin_quality": 0.0, "hair_visibility": 0.0, "attire_visibility": 0.0},
        components={"eye_sharpness": _eye_sharpness, "expression": _expression,
                    "composition": _composition, "exposure": _exposure,
                    "prominence": _prominence, "face_angle": _face_angle},
        pending_signals=["skin_quality", "hair_visibility", "attire_visibility (dress/suit)",
                         "gender (bride/groom split)"],
    )


_HEADS: Dict[SceneCategory, RankingHead] = {
    SceneCategory.BRIDE_PORTRAIT: _single_subject_head("bride_portrait"),
    SceneCategory.GROOM_PORTRAIT: _single_subject_head("groom_portrait"),
    SceneCategory.COUPLE_PORTRAIT: RankingHead(
        name="couple_portrait",
        weights={"both_eyes_open": 0.28, "eye_sharpness": 0.24, "expression": 0.18,
                 "composition": 0.14, "exposure": 0.08, "background_separation": 0.08},
        components={"both_eyes_open": _all_eyes_open, "eye_sharpness": _eye_sharpness,
                    "expression": _expression, "composition": _composition,
                    "exposure": _exposure, "background_separation": _background_separation},
        pending_signals=[],   # background_separation is real in THOROUGH mode; 0.5 otherwise
    ),
    SceneCategory.FAMILY_GROUP: RankingHead(
        name="family_group",
        # "everyone visible, nobody blinking, faces equally sharp" — the group priorities.
        weights={"no_blink": 0.32, "equal_sharpness": 0.22, "composition": 0.14,
                 "exposure": 0.13, "no_cropped_faces": 0.11, "good_spacing": 0.08},
        components={"no_blink": _all_eyes_open, "equal_sharpness": _face_sharpness_uniformity,
                    "composition": _composition, "exposure": _exposure,
                    "no_cropped_faces": _not_cropped, "good_spacing": _good_spacing},
        pending_signals=[],
    ),
    SceneCategory.RECEPTION: RankingHead(
        name="reception",
        # Do NOT weight sharpness/blur: motion is often the craft here. Creative lighting
        # (low/high-key, backlit, silhouette, directional motion) is now a REAL signal and
        # REWARDS the look instead of penalising the softness.
        weights={"expression": 0.35, "creative_lighting": 0.25, "exposure": 0.20,
                 "composition": 0.20, "dance_energy": 0.0},
        components={"expression": _expression, "creative_lighting": _creative_lighting,
                    "exposure": _exposure, "composition": _composition},
        pending_signals=["dance_energy"],
    ),
    SceneCategory.DETAIL_SHOT: RankingHead(
        name="detail_shot",
        weights={"sharpness": 0.45, "composition": 0.30, "exposure": 0.25, "symmetry": 0.0},
        components={"sharpness": _detail_sharpness, "composition": _composition,
                    "exposure": _exposure},
        pending_signals=["symmetry"],
    ),
}

# Categories that reuse a head above (same scoring logic).
_ALIASES: Dict[SceneCategory, SceneCategory] = {
    SceneCategory.LARGE_GROUP: SceneCategory.FAMILY_GROUP,
    SceneCategory.BRIDAL_PARTY: SceneCategory.FAMILY_GROUP,
    SceneCategory.DANCE_FLOOR: SceneCategory.RECEPTION,
    SceneCategory.CREATIVE_MOTION: SceneCategory.RECEPTION,
    SceneCategory.CEREMONY: SceneCategory.COUPLE_PORTRAIT,
    SceneCategory.VENUE_WIDE: SceneCategory.DETAIL_SHOT,
    SceneCategory.FOOD_DECOR: SceneCategory.DETAIL_SHOT,
}

# A general head for CANDID / OTHER: the balanced score the engine already computes.
_GENERAL = RankingHead(
    name="general",
    weights={"quality": 0.6, "expression": 0.2, "composition": 0.2},
    components={"quality": lambda s: _clamp01(s.quality_score),
                "expression": _expression, "composition": _composition},
)


def head_for(category: SceneCategory) -> RankingHead:
    """The ranking head for a scene category. Unknown/uncovered -> the general head.
    This is the ONLY seam callers use — new categories or heads never change call-sites."""
    if category in _HEADS:
        return _HEADS[category]
    if category in _ALIASES:
        return _HEADS[_ALIASES[category]]
    return _GENERAL


def score_in_category(sig: "FrameSignals", category: SceneCategory) -> float:
    """Convenience: classify already done, rank the frame with its category's head."""
    return head_for(category).score(sig)

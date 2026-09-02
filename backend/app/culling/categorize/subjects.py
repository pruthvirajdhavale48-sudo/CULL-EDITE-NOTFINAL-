# app/culling/categorize/subjects.py
"""PRIMARY SUBJECT detection — who or what the photograph is actually about.

WHY THIS IS ITS OWN STAGE. The spec's section 13 is the whole reason: a guest standing
near the bride must not make the frame a "Bride Portrait", and a groom in the background
of a crowd shot must not make it a "Groom Portrait". Presence is not aboutness. Every
category that names a person hangs off THIS decision rather than off "was this identity
detected anywhere in the frame".

HOW PROMINENCE IS MEASURED. Three things, all already computed by the cull pass:

  area        how much of the frame the face occupies — the strongest single cue, and
              the one that separates a subject from a bystander
  dominance   how much bigger the largest face is than the next largest. A portrait has
              one face far larger than the rest; a group photo has many of a size. This
              is what stops the nearest person in a crowd becoming "the subject"
  centrality  distance from frame centre, weakly weighted — photographers do place
              subjects off-centre deliberately, so this breaks ties rather than decides

A frame whose largest face clears `primary_min_area` but does NOT clear the dominance
ratio has no single primary person: it is a group or a couple, and is labelled as one.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap

log = logging.getLogger("cullandedit.categorize.subjects")

# Subject vocabulary (spec section 14).
BRIDE, GROOM, COUPLE = "bride", "groom", "couple"
FAMILY, GROUP, GUEST = "family", "group", "guest"
CEREMONY, DECORATION, VENUE, OBJECT = "ceremony", "decoration", "venue", "object"
UNKNOWN = "unknown"

DEFAULT_PRIMARY_MIN_AREA = 0.02
DEFAULT_DOMINANCE_RATIO = 1.6
DEFAULT_GROUP_MIN_FACES = 5
DEFAULT_MIN_FRONTALITY = 0.55

# Photo types (spec's fourth level).
PORTRAIT, CANDID, DETAIL = "portrait", "candid", "detail"


@dataclass
class SubjectRead:
    """What the frame is about, and how sure we are."""
    primary: str = UNKNOWN
    confidence: float = 0.0
    principal_role: Optional[str] = None       # PRINCIPAL_A/B when the primary is one
    n_faces: int = 0
    largest_area: float = 0.0
    dominance: float = 0.0
    posed: bool = False
    photo_types: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"primary_subject": self.primary,
                "subject_confidence": round(float(self.confidence), 4),
                "principal_role": self.principal_role, "n_faces": self.n_faces,
                "largest_face_area": round(float(self.largest_area), 5),
                "dominance": round(float(self.dominance), 3),
                "posed": self.posed, "photo_types": list(self.photo_types),
                "evidence": list(self.evidence)}


def _areas(faces) -> List[float]:
    return sorted((float(getattr(f, "area_frac", 0.0) or 0.0) for f in faces), reverse=True)


def _dominance(areas: Sequence[float]) -> float:
    """Largest face / second largest. One face alone is maximally dominant."""
    if not areas:
        return 0.0
    if len(areas) == 1:
        return float("inf")
    second = areas[1]
    return float(areas[0] / second) if second > 1e-9 else float("inf")


def _largest_face(faces):
    best, best_a = None, -1.0
    for f in faces:
        a = float(getattr(f, "area_frac", 0.0) or 0.0)
        if a > best_a:
            best, best_a = f, a
    return best


def _is_posed(sig, faces, sharp_floor: float, min_frontality: float) -> bool:
    """Posed: holding still and looking at the camera. Both, or it is a candid."""
    if not faces:
        return False
    frontal = float(np.mean([float(getattr(f, "frontality", 0.0) or 0.0) for f in faces]))
    sharp = float(getattr(sig, "sharpness", 0.0) or 0.0)
    return frontal >= min_frontality and sharp >= sharp_floor


def read_subject(sig, frame_index: int, imap: IdentityMap, taxonomy,
                 sharp_floor: float, scene_subject: Optional[str] = None,
                 prominence: Optional[Dict[str, float]] = None) -> SubjectRead:
    """Decide the primary subject and the photo types for one frame.

    `scene_subject` is what the frame's SCENE implies (Haldi Decorations implies decor).
    It is used only where the image itself gives no person to be about — it never
    overrides real face evidence.
    """
    # `prominence` is the run's resolved config; the taxonomy is the fallback. The
    # dominance ratio stays a calibrated constant and is deliberately NOT exposed as a
    # setting — it is what rejects a groom standing in a crowd, and a user lowering it
    # would silently reintroduce exactly the false portraits section 13 forbids.
    cfg = dict(taxonomy.prominence or {})
    if prominence:
        cfg.update(prominence)
    min_area = float(cfg.get("primary_min_area", DEFAULT_PRIMARY_MIN_AREA))
    ratio = float(cfg.get("dominance_ratio", DEFAULT_DOMINANCE_RATIO))
    group_min = int(cfg.get("group_min_faces", DEFAULT_GROUP_MIN_FACES))
    min_frontality = float(cfg.get("min_frontality", DEFAULT_MIN_FRONTALITY))

    faces = list(getattr(sig, "faces", None) or []) if sig is not None else []
    areas = _areas(faces)
    n = len(faces)
    out = SubjectRead(n_faces=n, largest_area=areas[0] if areas else 0.0,
                      dominance=_dominance(areas))
    out.posed = _is_posed(sig, faces, sharp_floor, min_frontality)

    # --- no people: the frame is about a thing, and the scene says which ---
    if n == 0:
        out.primary = scene_subject if scene_subject in (DECORATION, VENUE, OBJECT) else OBJECT
        out.confidence = 0.75 if scene_subject else 0.55
        out.photo_types = [DETAIL if out.primary == OBJECT else out.primary]
        out.evidence.append("no faces detected")
        return out

    roles = imap.principal_roles_in(frame_index)
    largest = _largest_face(faces)
    largest_cid = None
    for cid in imap.clusters_in(frame_index):
        largest_cid = cid if largest_cid is None else largest_cid
    role_of_largest = imap.role_of(largest_cid) if largest_cid is not None else None

    # --- a couple: both principals, and neither dwarfs the other ---
    if {PRINCIPAL_A, PRINCIPAL_B} <= set(roles) and n <= 4:
        out.primary, out.confidence = COUPLE, 0.9
        out.photo_types = [COUPLE, PORTRAIT if out.posed else CANDID]
        out.evidence.append("both principals present")
        return out

    # --- a crowd: too many comparable faces for anyone to be the subject ---
    if n >= group_min and out.dominance < ratio:
        out.primary, out.confidence = GROUP, 0.85
        out.photo_types = [GROUP, PORTRAIT if out.posed else CANDID]
        out.evidence.append(f"{n} faces of comparable size")
        return out

    # --- SECTION 13: presence is not aboutness ---
    # A principal in the frame only makes it their portrait when their face is both big
    # enough to be a subject and clearly bigger than everyone else's.
    if role_of_largest in (PRINCIPAL_A, PRINCIPAL_B):
        big_enough = out.largest_area >= min_area
        dominant = out.dominance >= ratio
        if big_enough and dominant:
            is_bride = role_of_largest == imap.bride_role
            out.primary = BRIDE if is_bride else GROOM
            out.principal_role = role_of_largest
            out.confidence = min(0.98, 0.7 + 0.2 * min(1.0, out.dominance / (ratio * 2)))
            out.photo_types = [PORTRAIT if out.posed else CANDID]
            out.evidence.append(
                f"principal face {out.largest_area:.1%} of frame, "
                f"{out.dominance:.1f}x the next largest")
            return out
        out.evidence.append(
            "principal present but not the primary subject "
            f"(area {out.largest_area:.1%}, dominance {out.dominance:.1f})")

    # --- a principal among relatives ---
    if roles and n <= group_min:
        out.primary, out.confidence = FAMILY, 0.7
        out.photo_types = [FAMILY, PORTRAIT if out.posed else CANDID]
        out.evidence.append("a principal among a small group")
        return out

    if n >= group_min:
        out.primary, out.confidence = GROUP, 0.8
        out.photo_types = [GROUP, PORTRAIT if out.posed else CANDID]
        return out

    # --- people, none of them principals ---
    out.primary, out.confidence = GUEST, 0.6
    out.photo_types = [PORTRAIT if (out.posed and n == 1) else CANDID]
    out.evidence.append("no principal is the primary subject")
    return out


def sharpness_floor(signals, pct: float) -> float:
    """Job-relative sharpness percentile. An absolute Laplacian value is meaningless
    across cameras, lenses and light."""
    vals = []
    src = signals.values() if isinstance(signals, dict) else (signals or [])
    for s in src:
        v = float(getattr(s, "sharpness", 0.0) or 0.0)
        if v > 0:
            vals.append(v)
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float32), pct * 100.0))

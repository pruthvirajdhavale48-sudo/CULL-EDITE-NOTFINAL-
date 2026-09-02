# app/culling/categorize/classifier.py
"""Fusion: turn identity, segments and scene scores into two labels per frame.

Two ORTHOGONAL axes, deliberately kept apart:

  EVENT   decided per SEGMENT, by a confidence-weighted vote across its frames.
  SUBJECT decided per FRAME, from face count and identity.

They are orthogonal because they answer different questions — "when in the day is this"
and "who is in it" — and a frame can be confident about one and not the other. Collapsing
them into a single label set would force a frame with a clear bride portrait but an
ambiguous event into "unsorted", losing the half that was known.

COMPOSITE labels come from combining them: EVENT=haldi with PRINCIPAL_A dominant is
`bride_haldi`. Which events split this way is taxonomy data (`principal_split`), not code.

UNSORTED IS A RESULT. Below a category's own floor the label is "unsorted" — never the
best of a bad set. A photographer can find an unsorted frame; they cannot find a frame
filed confidently under the wrong event.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap

log = logging.getLogger("cullandedit.categorize.classifier")

UNSORTED = "unsorted"

# SUBJECT keys. Named here only so the mapping below is readable; every one is defined
# in the taxonomy, and a taxonomy that omits one simply never emits it.
BRIDE_PORTRAIT = "bride_portrait"
GROOM_PORTRAIT = "groom_portrait"
COUPLE = "couple"
GROUP_PHOTO = "group_photo"
FAMILY = "family"
CANDID = "candid"
DETAIL = "detail"

# Temperature for turning cosine similarities into a distribution over categories.
#
# CALIBRATED, not inherited. CLIP's own trained scale is ~100, which is right for a
# contrastive loss over thousands of candidates and badly wrong here: MEASURED on the
# 9-category taxonomy it saturates each frame to a one-hot vector, which collapses the
# confidence-weighted vote back into the per-frame argmax this design exists to avoid.
#
# Measured separation over 9 categories, realistic CLIP cosines (~0.20 background,
# ~0.30 for a true match):
#     scale  10   clear winner 0.254   nothing matches 0.121   (too flat to gate)
#     scale  20   clear winner 0.480   nothing matches 0.132   <- floors 0.22-0.24 fit
#     scale  50   clear winner 0.949   nothing matches 0.171   (over-confident)
LOGIT_SCALE = 20.0

DEFAULT_GROUP_MIN_FACES = 5
DEFAULT_MIN_FRONTALITY = 0.55
DEFAULT_MIN_SHARPNESS_PCT = 0.45


@dataclass
class FrameLabels:
    """Everything categorisation concluded about one frame. Additive metadata only —
    this object never carries a bucket, a rating or a colour label."""
    index: int
    basename: str = ""
    segment: int = -1
    event: str = UNSORTED
    event_confidence: float = 0.0
    subject: str = UNSORTED
    composite: Optional[str] = None
    principals: List[str] = field(default_factory=list)
    n_faces: int = 0

    @property
    def event_leaf(self) -> str:
        """The event label a user files by: the composite when there is one."""
        return self.composite or self.event

    def to_dict(self) -> dict:
        return {"index": self.index, "basename": self.basename, "segment": self.segment,
                "event": self.event, "event_leaf": self.event_leaf,
                "event_confidence": round(float(self.event_confidence), 4),
                "subject": self.subject, "composite": self.composite,
                "principals": list(self.principals), "n_faces": self.n_faces}


def _is_posed(sig, sharp_floor: float, min_frontality: float) -> bool:
    """A posed group holds still and looks at the camera; a candid does neither.

    All three must hold. Sharpness is compared against a job-relative floor rather than
    an absolute Laplacian value, because that number is meaningless across cameras,
    lenses and light — the same scene shot at f/1.2 and f/8 differs by an order of
    magnitude with neither being 'unsharp'.
    """
    faces = getattr(sig, "faces", None) or []
    if not faces:
        return False
    frontal = float(np.mean([float(getattr(f, "frontality", 0.0)) for f in faces]))
    sharp = float(getattr(sig, "sharpness", 0.0) or 0.0)
    return frontal >= min_frontality and sharp >= sharp_floor


def classify_subject(sig, principal_roles: Sequence[str], imap: IdentityMap,
                     sharp_floor: float, group_cfg: Dict[str, float]) -> str:
    """Face count + identity -> SUBJECT. The spec's mapping table, in order.

    Order matters: the principal rules are checked before the count rules, so a couple
    photographed among guests is still a couple.
    """
    faces = getattr(sig, "faces", None) or []
    n = len(faces)
    min_faces = int(group_cfg.get("min_faces", DEFAULT_GROUP_MIN_FACES))
    min_frontality = float(group_cfg.get("min_frontality", DEFAULT_MIN_FRONTALITY))

    if n == 0:
        return DETAIL

    bride, groom = imap.bride_role, imap.groom_role
    roles = set(principal_roles)

    if n == 1 and len(roles) == 1:
        if bride in roles:
            return BRIDE_PORTRAIT
        if groom in roles:
            return GROOM_PORTRAIT
    if n == 2 and {PRINCIPAL_A, PRINCIPAL_B} <= roles:
        return COUPLE
    if n >= min_faces:
        return GROUP_PHOTO if _is_posed(sig, sharp_floor, min_frontality) else CANDID
    # 2-4 faces including a principal is the family/relatives case; without one it is
    # guests being guests.
    if roles:
        return FAMILY
    return CANDID


def _sharpness_floor(signals, pct: float) -> float:
    vals = [float(getattr(s, "sharpness", 0.0) or 0.0) for s in (signals or [])]
    vals = [v for v in vals if v > 0]
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float32), pct * 100.0))


def vote_segment_event(scores: np.ndarray, owners: Sequence[str],
                       taxonomy) -> tuple[str, float]:
    """Confidence-weighted vote over a segment's frames -> one EVENT.

    Not a per-frame argmax then a majority: an argmax discards HOW confident each frame
    was, so fifty frames at 0.9 for `ceremony` can be outvoted by fifty-one at 0.26 for
    `reception`. Each frame contributes its actual score to every category, and the
    winner must clear its own floor.
    """
    if scores.size == 0:
        return UNSORTED, 0.0
    keys = sorted(set(owners))

    # Per frame: each category's score is its best prompt.
    per_cat = np.stack([scores[:, [j for j, o in enumerate(owners) if o == k]].max(axis=1)
                        for k in keys], axis=1)                       # (n_frames, n_cats)

    # Then a softmax ACROSS categories, per frame, before averaging. This is what makes
    # the floor mean something: a raw CLIP cosine is not a confidence — its absolute value
    # drifts with prompt wording and image statistics, so a fixed floor against it is
    # untunable. A softmax normalises against the actual candidate set, giving "how much
    # more does this look like haldi than like anything else", which is the question a
    # floor should be gating. LOGIT_SCALE is CLIP's own trained temperature.
    z = per_cat * LOGIT_SCALE
    z = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

    # Average the per-frame distributions, not the per-frame winners: a frame that was
    # 0.9 confident must count for more than one that was 0.26, which a majority vote
    # over argmaxes throws away.
    mean = probs.mean(axis=0)
    bi = int(np.argmax(mean))
    best, conf = keys[bi], float(mean[bi])
    if conf < taxonomy.floor_for("event", best):
        return UNSORTED, conf
    return best, conf


def resolve_composite(event: str, dominant: Optional[str], imap: IdentityMap,
                      taxonomy) -> Optional[str]:
    """EVENT + dominant principal -> composite leaf, when the taxonomy defines one."""
    cat = taxonomy.event.get(event)
    if cat is None or not cat.principal_split or not dominant:
        return None
    # `principal_split` is written in bride/groom terms as A/B; the bride may be either
    # role, so resolve through the swappable field rather than assuming A is the bride.
    slot = "A" if dominant == imap.bride_role else "B"
    return cat.principal_split.get(slot)


def dominant_principal(segment, imap: IdentityMap) -> Optional[str]:
    """Which principal owns a segment: the one in more of its frames, if either is."""
    counts = {PRINCIPAL_A: 0, PRINCIPAL_B: 0}
    for i in segment.indices:
        for r in imap.principal_roles_in(i):
            if r in counts:
                counts[r] += 1
    a, b = counts[PRINCIPAL_A], counts[PRINCIPAL_B]
    if a == b:
        return None
    return PRINCIPAL_A if a > b else PRINCIPAL_B


def classify_job(frames, signals, segments, imap: IdentityMap,
                 segment_scores: Dict[int, np.ndarray], owners: Sequence[str],
                 taxonomy) -> List[FrameLabels]:
    """Produce one FrameLabels per frame. Never touches bucket, rating or colour."""
    group_cfg = taxonomy.group_photo or {}
    sharp_floor = _sharpness_floor(
        signals, float(group_cfg.get("min_sharpness_pct", DEFAULT_MIN_SHARPNESS_PCT)))

    out: List[FrameLabels] = [None] * len(frames)          # type: ignore[list-item]
    for seg in segments:
        scores = segment_scores.get(seg.index)
        if scores is None or getattr(scores, "size", 0) == 0:
            seg.event, seg.event_confidence = UNSORTED, 0.0
        else:
            seg.event, seg.event_confidence = vote_segment_event(scores, owners, taxonomy)
        seg.dominant_principal = dominant_principal(seg, imap)

        for i in seg.indices:
            sig = signals[i] if signals and i < len(signals) else None
            roles = imap.principal_roles_in(i)
            subject = (classify_subject(sig, roles, imap, sharp_floor, group_cfg)
                       if sig is not None else UNSORTED)
            composite = (resolve_composite(seg.event, seg.dominant_principal, imap, taxonomy)
                         if seg.event != UNSORTED else None)
            out[i] = FrameLabels(
                index=i, basename=getattr(frames[i], "basename", "") or "",
                segment=seg.index, event=seg.event,
                event_confidence=seg.event_confidence, subject=subject,
                composite=composite, principals=roles,
                n_faces=len(getattr(sig, "faces", None) or []) if sig is not None else 0)

    # A frame in no segment cannot happen (segmenter covers every index), but a defensive
    # fill keeps the output length equal to the input length no matter what.
    for i in range(len(frames)):
        if out[i] is None:
            out[i] = FrameLabels(index=i, basename=getattr(frames[i], "basename", "") or "")
    return out

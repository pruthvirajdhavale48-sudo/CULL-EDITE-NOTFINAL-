# app/culling/categorize/labels.py
"""MULTI-LABEL classification: every label a frame earns, each with its own confidence.

The v1 design gave a frame one event and one subject. That is wrong for this material —
a bride sitting during her haldi is genuinely Bride Haldi AND Bride Portraits AND
Portrait AND Candid, and a photographer looking for any one of those expects to find it.
So a frame carries every label that clears its own floor.

FOUR LEVELS, resolved in order, each narrowing the next:

    Event      per segment      "this block of the day is the haldi"
    Scene      per frame, but scored ONLY against its event's scenes
    Subject    per frame, from prominence (subjects.py)
    PhotoType  per frame, from posing and composition

Scoping scenes under their event is the main defence against the confusions the spec
calls out. Bride Portrait vs Bride Haldi is not two prompts fighting over one image: the
segment decides it is haldi, and only then are haldi's scenes scored.

CONTEXT (spec section 5) blends a frame's own visual score with its neighbours':

    final = visual * (1 - w) + context * w

with two guards against contamination. A frame whose OWN visual score is below
`min_visual` cannot be dragged over the line by its neighbours, and context is drawn only
from within the same segment, so a haldi block never leaks into the wedding block
that follows it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .identity import IdentityMap
from .subjects import SubjectRead

log = logging.getLogger("cullandedit.categorize.labels")

UNCLASSIFIED = "unknown"
LOGIT_SCALE = 20.0            # calibrated in classifier.py; see its note


@dataclass
class Label:
    """One category assignment. `source` is how it was reached, which the UI needs in
    order to show a manual override differently from a model guess."""
    key: str
    name: str
    confidence: float
    axis: str                          # event | scene | subject | photo_type
    source: str = "auto"               # auto | context | manual | rule
    uncertain: bool = False

    def to_dict(self) -> dict:
        return {"key": self.key, "name": self.name,
                "confidence": round(float(self.confidence), 4),
                "axis": self.axis, "source": self.source, "uncertain": self.uncertain}


@dataclass
class FrameClassification:
    """The spec's normalised metadata for one frame."""
    index: int
    basename: str = ""
    segment: int = -1
    event: Optional[str] = None
    scene: Optional[str] = None
    primary_subject: str = UNCLASSIFIED
    subject_confidence: float = 0.0
    categories: List[Label] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    manual: List[str] = field(default_factory=list)

    def names(self) -> List[str]:
        return [l.name for l in self.categories]

    def keys(self) -> List[str]:
        return [l.key for l in self.categories]

    def to_dict(self) -> dict:
        return {"index": self.index, "basename": self.basename, "segment": self.segment,
                "event": self.event, "scene": self.scene,
                "primary_subject": self.primary_subject,
                "subject_confidence": round(float(self.subject_confidence), 4),
                "categories": [l.to_dict() for l in self.categories],
                "evidence": list(self.evidence), "manual": list(self.manual)}


# --------------------------------------------------------------------------- scoring
def softmax_over(per_cat: np.ndarray, scale: float = LOGIT_SCALE) -> np.ndarray:
    """Cosine similarities -> a distribution over the candidate set.

    A raw CLIP cosine is not a confidence: its absolute value drifts with prompt wording
    and image statistics, so a fixed floor against it is untunable. Normalising against
    the actual candidate set gives "how much more does this look like X than anything
    else", which is the question a floor should gate.
    """
    z = per_cat * scale
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def per_category(scores: np.ndarray, owners: Sequence[str]) -> tuple[np.ndarray, List[str]]:
    """(n_frames, n_categories) — each category scored by its best prompt."""
    keys = sorted(set(owners))
    if scores.size == 0:
        return np.zeros((0, len(keys)), dtype=np.float32), keys
    cols = [[j for j, o in enumerate(owners) if o == k] for k in keys]
    return np.stack([scores[:, c].max(axis=1) for c in cols], axis=1), keys


def blend_context(probs: np.ndarray, weight: float, min_visual: float,
                  neighbours: int) -> np.ndarray:
    """Blend each frame's distribution with its neighbours' within one segment.

    Never a copy of the previous frame: the frame's own score always carries
    `1 - weight`, and a category the frame itself scored below `min_visual` is held at
    its visual value so context cannot invent it.
    """
    n = probs.shape[0]
    if n < 2 or weight <= 0:
        return probs
    out = np.empty_like(probs)
    for i in range(n):
        lo, hi = max(0, i - neighbours), min(n, i + neighbours + 1)
        ctx = np.concatenate([probs[lo:i], probs[i + 1:hi]], axis=0)
        if ctx.size == 0:
            out[i] = probs[i]
            continue
        blended = probs[i] * (1.0 - weight) + ctx.mean(axis=0) * weight
        # Contamination guard: context may strengthen what the frame already saw a
        # trace of, never conjure what it did not.
        out[i] = np.where(probs[i] < min_visual, probs[i], blended)
    return out


# --------------------------------------------------------------------------- assembly
def _mk(key: str, axis: str, conf: float, taxonomy, thresholds: Dict[str, float],
        source: str = "auto") -> Label:
    med = float(thresholds.get("medium", 0.65))
    high = float(thresholds.get("high", 0.85))
    return Label(key=key, name=taxonomy.label_for(axis, key), confidence=float(conf),
                 axis=axis, source=source,
                 uncertain=(conf < high and conf >= med) or conf < med)


def build_frame_labels(index: int, basename: str, segment_index: int,
                       event: Optional[str], event_conf: float,
                       scene: Optional[str], scene_conf: float,
                       read: SubjectRead, taxonomy,
                       thresholds: Dict[str, float],
                       min_confidence: float = 0.0) -> FrameClassification:
    """Assemble every label this frame earns, in hierarchy order.

    `min_confidence` is the user's global floor. It is applied ON TOP of each category's
    own floor, so it can only ever withhold a label, never grant one.
    """
    low = max(float(thresholds.get("low", thresholds.get("medium", 0.65))),
              float(min_confidence or 0.0))
    fc = FrameClassification(index=index, basename=basename, segment=segment_index,
                             event=event, scene=scene,
                             primary_subject=read.primary,
                             subject_confidence=read.confidence,
                             evidence=list(read.evidence))
    out: List[Label] = []

    mc = float(min_confidence or 0.0)
    if event and event_conf >= max(taxonomy.floor_for("event", event), mc):
        out.append(_mk(event, "event", event_conf, taxonomy, thresholds))
    if scene and scene_conf >= max(taxonomy.floor_for("scene", scene), mc):
        out.append(_mk(scene, "scene", scene_conf, taxonomy, thresholds))

    # SUBJECT — the category that names a person, gated on prominence, not presence.
    if read.primary != UNCLASSIFIED and read.confidence >= low:
        out.append(_mk(read.primary, "subject", read.confidence, taxonomy, thresholds))

    # PHOTO TYPE — composition, always available, so it inherits the subject's
    # confidence rather than being scored separately.
    for pt in read.photo_types:
        if pt in taxonomy.photo_type:
            out.append(_mk(pt, "photo_type", read.confidence, taxonomy, thresholds))

    # Dedup by (axis, key), keeping the most confident.
    best: Dict[tuple, Label] = {}
    for l in out:
        k = (l.axis, l.key)
        if k not in best or l.confidence > best[k].confidence:
            best[k] = l
    fc.categories = sorted(best.values(), key=lambda l: -l.confidence)
    if not fc.categories:
        fc.categories = [Label(UNCLASSIFIED, taxonomy.label_for("subject", UNCLASSIFIED),
                               0.0, "subject", "auto", uncertain=True)]
    return fc


def apply_manual(fc: FrameClassification, manual_keys: Sequence[str],
                 taxonomy) -> FrameClassification:
    """Manual categories ALWAYS override automatic ones (spec section 11).

    Override, not merge: an automatic label the user contradicted is removed, not left
    sitting beside their correction. Automatic labels on other axes are kept, because a
    correction to the scene says nothing about the photo type.
    """
    if not manual_keys:
        return fc
    axes = set()
    manual: List[Label] = []
    scene_parents = taxonomy.all_scene_keys()
    for key in manual_keys:
        axis = ("scene" if key in scene_parents else
                "event" if key in taxonomy.event else
                "photo_type" if key in taxonomy.photo_type else "subject")
        axes.add(axis)
        manual.append(Label(key=key, name=taxonomy.label_for(axis, key), confidence=1.0,
                            axis=axis, source="manual"))
        if axis == "scene":
            parent = scene_parents.get(key)
            if parent and parent not in [m.key for m in manual]:
                manual.append(Label(key=parent, name=taxonomy.label_for("event", parent),
                                    confidence=1.0, axis="event", source="manual"))
                axes.add("event")
    kept = [l for l in fc.categories if l.axis not in axes]
    fc.categories = sorted(manual + kept, key=lambda l: (-l.confidence, l.axis))
    fc.manual = list(manual_keys)
    for l in manual:
        if l.axis == "event":
            fc.event = l.key
        elif l.axis == "scene":
            fc.scene = l.key
        elif l.axis == "subject":
            fc.primary_subject = l.key
    return fc

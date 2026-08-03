"""Score one candidate crop against the cached scene graph (spec #4/#10).

Two parts, in order:

  HARD REJECTS (spec #4/#5) — a crop that cuts a face, drops a person, or presses the
  subject against the edge is DISQUALIFIED outright (score -1), never merely penalised. In
  wedding work a cut face is unusable no matter how good the composition, so it must be a
  gate, not a weight.

  WEIGHTED SCORE — for surviving candidates, a 0..1 blend of composition terms
  (subject coverage, eye-line on the upper third, headroom, balance, edge safety, saliency
  placement, sensible tightness). Every weight lives in settings.Weights and every term is
  documented at its computation.

Each term returns 0..1 and carries a human-readable note, so the engine can report WHY a
crop won and why others were rejected (spec #14).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .analyze import SceneGraph
from .settings import CropSettings

Rect = Tuple[float, float, float, float]

REJECT = -1.0


@dataclass
class Scored:
    rect: Rect
    score: float
    terms: Dict[str, float] = field(default_factory=dict)
    rejected: Optional[str] = None      # reason, if hard-rejected


def _overlap_frac(box: Rect, crop: Rect) -> float:
    """Fraction of `box` (l,t,r,b) that lies inside `crop`."""
    il = max(box[0], crop[0]); it = max(box[1], crop[1])
    ir = min(box[2], crop[2]); ib = min(box[3], crop[3])
    if ir <= il or ib <= it:
        return 0.0
    inter = (ir - il) * (ib - it)
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / area if area > 1e-9 else 0.0


def _hard_rejects(crop: Rect, g: SceneGraph, s: CropSettings) -> Optional[str]:
    """Return a rejection reason, or None if the crop is admissible."""
    cl, ct, cr, cb = crop
    cw, ch = cr - cl, cb - ct
    margin_x = s.safe_margin * min(cw, ch)
    margin_y = margin_x

    for f in g.faces:
        x, y, bw, bh = f.box
        box = (x / g.w, y / g.h, (x + bw) / g.w, (y + bh) / g.h)
        cov = _overlap_frac(box, crop)
        # A face must be almost entirely inside — a clipped face is a dead photo (spec #5).
        if cov < 0.92:
            return "would cut a face"
        # ...and not jammed against the crop edge (no breathing room) — spec #11.
        if (box[0] < cl + margin_x or box[2] > cr - margin_x or
                box[1] < ct + margin_y or box[3] > cb - margin_y):
            return "face touching the edge"

    # A subject region (dress/veil/body) that's substantially cut = reject (spec #4/#6).
    sb = g.subject_bbox()
    if sb is not None:
        if _overlap_frac(sb, crop) < 0.80:
            return "would cut the subject (dress/body)"

    # BODY-PART PROTECTION (spec #5): the crop edge must not pass THROUGH a visible joint —
    # a hand/foot chopped off right at the wrist/ankle is the classic bad crop. A joint may
    # be cleanly inside (kept) or cleanly outside (a headshot excluding the wrists is fine),
    # but not sitting in the safe-margin band straddling an edge.
    from . import pose
    for person in g.people:
        for idx, name in pose.PROTECTED.items():
            pt = person.visible(idx)
            if pt is None:
                continue
            px, py = pt[0] / g.w, pt[1] / g.h
            inside = (cl <= px <= cr and ct <= py <= cb)
            if not inside:
                continue                          # limb excluded cleanly — allowed
            # Inside: how close to the nearest edge? Within the margin = cut through it.
            if (px - cl < margin_x or cr - px < margin_x or
                    py - ct < margin_y or cb - py < margin_y):
                return f"would crop through a {name}"

    return None


def _term_subject_coverage(crop: Rect, g: SceneGraph) -> float:
    """How much of the subject/saliency energy the crop retains. Keeping the subject whole
    and central scores high."""
    if g.subject_mask is not None and g.subject_mask.any():
        import numpy as np
        H, W = g.h, g.w
        x0, y0 = int(crop[0] * W), int(crop[1] * H)
        x1, y1 = int(crop[2] * W), int(crop[3] * H)
        total = float(g.subject_mask.sum()) + 1e-6
        kept = float(g.subject_mask[y0:y1, x0:x1].sum())
        return min(1.0, kept / total)
    sb = g.subject_bbox()
    return _overlap_frac(sb, crop) if sb else 0.5


def _term_face_thirds(crop: Rect, g: SceneGraph, s: CropSettings) -> float:
    """Eyes near the upper-third line = classic portrait framing (spec #13)."""
    if not g.faces:
        return 0.5
    big = max(g.faces, key=lambda f: f.area_frac)
    eye = big.eye_y / g.h
    ch = crop[3] - crop[1]
    if ch <= 1e-6:
        return 0.0
    rel = (eye - crop[1]) / ch                       # eye height within the crop, 0..1
    return max(0.0, 1.0 - abs(rel - s.eye_line_target) / 0.30)


def _term_headroom(crop: Rect, g: SceneGraph, s: CropSettings) -> float:
    """Natural space above the top of the head — scene-dependent (spec #7/#13)."""
    if not g.faces:
        return 0.5
    big = max(g.faces, key=lambda f: f.area_frac)
    _x, y, _bw, bh = big.box
    head_top = y / g.h
    ch = crop[3] - crop[1]
    room = (head_top - crop[1]) / ch if ch > 1e-6 else 0.0     # fraction of crop above head
    face_h = bh / g.h / ch if ch > 1e-6 else 0.0
    want = s.headroom_target.get(g.scene, s.headroom_target["default"]) * face_h
    # Peak at the target, falling off both ways (too little = cramped, too much = floating).
    return max(0.0, 1.0 - abs(room - want) / max(want + 0.08, 0.12))


def _term_balance(crop: Rect, g: SceneGraph) -> float:
    """Subject centred horizontally, or sitting on a vertical thirds line."""
    sb = g.subject_bbox()
    if sb is None:
        return 0.5
    sc = (sb[0] + sb[2]) / 2.0
    cw = crop[2] - crop[0]
    rel = (sc - crop[0]) / cw if cw > 1e-6 else 0.5
    # Reward proximity to centre OR either third.
    return max(0.0, 1.0 - min(abs(rel - 0.5), abs(rel - 1 / 3), abs(rel - 2 / 3)) / 0.25)


def _term_edge_safety(crop: Rect, g: SceneGraph, s: CropSettings) -> float:
    """Penalise strong saliency energy sitting right on the crop border (a distraction or a
    person half-entering frame at the edge) — spec #9/#11. Soft version of the hard reject."""
    if g.saliency is None:
        return 0.7
    import numpy as np
    H, W = g.h, g.w
    x0, y0 = int(crop[0] * W), int(crop[1] * H)
    x1, y1 = int(crop[2] * W), int(crop[3] * H)
    sub = g.saliency[y0:y1, x0:x1]
    if sub.size == 0:
        return 0.0
    band = max(2, int(min(sub.shape) * s.safe_margin))
    edges = np.concatenate([sub[:band].ravel(), sub[-band:].ravel(),
                            sub[:, :band].ravel(), sub[:, -band:].ravel()])
    return float(max(0.0, 1.0 - edges.mean()))


def _term_saliency_center(crop: Rect, g: SceneGraph) -> float:
    """Reward visual weight sitting near the thirds power-points, not the dead centre."""
    if g.saliency is None:
        return 0.5
    import numpy as np
    H, W = g.h, g.w
    x0, y0 = int(crop[0] * W), int(crop[1] * H)
    x1, y1 = int(crop[2] * W), int(crop[3] * H)
    sub = g.saliency[y0:y1, x0:x1]
    if sub.sum() < 1e-6:
        return 0.5
    ys, xs = np.mgrid[0:sub.shape[0], 0:sub.shape[1]].astype(np.float32)
    cx = float((xs * sub).sum() / sub.sum()) / max(sub.shape[1], 1)
    cy = float((ys * sub).sum() / sub.sum()) / max(sub.shape[0], 1)
    d = min(np.hypot(cx - a, cy - b) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3))
    return float(max(0.0, 1.0 - d / 0.4))


def _term_tightness(crop: Rect, g: SceneGraph, s: CropSettings) -> float:
    """Prefer a crop whose zoom suits the scene — portraits tighter, groups looser."""
    area = (crop[2] - crop[0]) * (crop[3] - crop[1])
    want = {"portrait": 0.55, "couple": 0.65, "group": 0.85,
            "detail": 0.5}.get(g.scene, 0.7)
    return max(0.0, 1.0 - abs(area - want) / 0.5)


def score(crop: Rect, g: SceneGraph, s: CropSettings) -> Scored:
    reason = _hard_rejects(crop, g, s)
    if reason:
        return Scored(rect=crop, score=REJECT, rejected=reason)

    w = s.weights
    terms = {
        "subject_coverage": _term_subject_coverage(crop, g),
        "face_thirds": _term_face_thirds(crop, g, s),
        "headroom": _term_headroom(crop, g, s),
        "horizontal_balance": _term_balance(crop, g),
        "edge_safety": _term_edge_safety(crop, g, s),
        "saliency_center": _term_saliency_center(crop, g),
        "tightness": _term_tightness(crop, g, s),
    }
    weights = {
        "subject_coverage": w.subject_coverage, "face_thirds": w.face_thirds,
        "headroom": w.headroom, "horizontal_balance": w.horizontal_balance,
        "edge_safety": w.edge_safety, "saliency_center": w.saliency_center,
        "tightness": w.tightness,
    }
    # Terms that don't apply (no faces -> face_thirds/headroom return 0.5 neutral) still
    # carry their weight, so a faceless venue isn't judged on eye-lines it doesn't have.
    total_w = sum(weights.values())
    val = sum(terms[k] * weights[k] for k in terms) / max(total_w, 1e-6)
    return Scored(rect=crop, score=float(val), terms=terms)

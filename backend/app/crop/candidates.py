"""Generate many candidate crops, then let the scorer choose (spec #3).

A candidate is a normalised rect (l, t, r, b) at the TARGET aspect ratio. We sweep zoom
(how much of the frame the crop fills) and position (where that window sits), biased so the
subject is near the composition power-points rather than dead-centre — the old behaviour was
one centred crop, which is exactly what made it look mechanical.

Everything stays inside the frame, so a candidate can never require pixels that don't exist.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

Rect = Tuple[float, float, float, float]      # normalised l, t, r, b


def _window(cx: float, cy: float, cw: float, ch: float) -> Optional[Rect]:
    """A cw x ch window centred on (cx, cy), shifted to stay fully inside [0,1]."""
    l = cx - cw / 2.0
    t = cy - ch / 2.0
    l = min(max(l, 0.0), 1.0 - cw)
    t = min(max(t, 0.0), 1.0 - ch)
    if cw > 1.0 + 1e-6 or ch > 1.0 + 1e-6:
        return None
    return (float(l), float(t), float(l + cw), float(t + ch))


def generate(frame_aspect: float, target_aspect: float,
             subject_center: Tuple[float, float],
             pos_steps: int = 3, zoom_steps: int = 5,
             zoom_min: float = 0.62, zoom_max: float = 1.0,
             zoom_bias: float = 1.0) -> List[Rect]:
    """Candidate rects at `target_aspect` (w/h in the crop's own pixel space).

    `frame_aspect` is the source w/h. `subject_center` (normalised) is where the sweep is
    centred so most candidates actually contain the subject.
    """
    # Largest window of the target ratio that fits the frame, in normalised coords.
    # If the target is wider than the frame, width is the binding dimension, else height.
    if target_aspect >= frame_aspect:
        max_w = 1.0
        max_h = (frame_aspect / target_aspect)
    else:
        max_h = 1.0
        max_w = (target_aspect / frame_aspect)

    cx0, cy0 = subject_center
    out: List[Rect] = []
    seen = set()
    for zi in range(zoom_steps):
        z = zoom_min + (zoom_max - zoom_min) * (zi / max(zoom_steps - 1, 1))
        z = min(1.0, z * zoom_bias)
        cw, ch = max_w * z, max_h * z
        # Spread candidate centres around the subject, within the legal range.
        for pi in range(-pos_steps, pos_steps + 1):
            for pj in range(-pos_steps, pos_steps + 1):
                dx = (pi / max(pos_steps, 1)) * (cw / 2.0)
                dy = (pj / max(pos_steps, 1)) * (ch / 2.0)
                r = _window(cx0 + dx, cy0 + dy, cw, ch)
                if r is None:
                    continue
                key = (round(r[0], 3), round(r[1], 3), round(r[2], 3), round(r[3], 3))
                if key not in seen:
                    seen.add(key)
                    out.append(r)
    return out

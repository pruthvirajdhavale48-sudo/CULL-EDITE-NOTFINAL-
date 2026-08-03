"""Auto-crop for a straightened frame.

Rotating an image exposes empty triangles at the corners. The crop removes them —
and NOTHING ELSE. This module exists because the previous implementation conflated
"straighten" with "crop": it cropped frames it hadn't even rotated, which is what the
user was seeing.

Two hard rules:

  1. **No rotation → no crop.** A zero-degree correction returns None. A crop must
     never be the side effect of an analysis that decided to do nothing.

  2. **The aspect ratio is preserved.** Photographers deliver 3:2 (or whatever the
     camera shot); handing back a subtly different ratio breaks album layouts.

The maths: the largest axis-aligned rectangle of a given aspect ratio that fits
inside a W×H rectangle rotated by θ has a closed-form solution, so no search is
needed. For a 1° correction that costs ~3% of the frame; for 5°, ~15%.

`protect_subject` then checks the result against the detected faces. If the crop
would slice into someone's head, the rotation is reported as unsafe rather than
quietly beheading the bride.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .result import CropRect


def largest_inscribed_rect(w: float, h: float, angle_deg: float) -> Tuple[float, float]:
    """Largest rectangle of the SAME aspect ratio that fits inside a rotated frame.

    Note this is NOT the maximum-area inscribed rectangle — that one changes the aspect
    ratio, which would hand the photographer a subtly different shape than they shot and
    break album layouts. We deliberately give up a little area to keep w:h exact.

    Derivation: take the crop `s·w × s·h`, centred and axis-aligned. Rotating it by θ
    back into the original frame gives an axis-aligned bounding box of
    `s(w·cos + h·sin) × s(w·sin + h·cos)`. Because the container is itself axis-aligned
    and convex, the crop fits exactly when that bounding box fits — so the largest
    scale is the smaller of the two ratios below. No search needed.
    """
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    angle = abs(math.radians(angle_deg))
    if angle < 1e-9:
        return w, h

    cos_a, sin_a = abs(math.cos(angle)), abs(math.sin(angle))
    scale = min(w / (w * cos_a + h * sin_a), h / (w * sin_a + h * cos_a))
    scale = max(0.0, min(1.0, scale))
    return w * scale, h * scale


def inscribed_crop(w: int, h: int, angle_deg: float) -> Optional[CropRect]:
    """Centred crop that removes the corners a rotation exposes. None if no rotation."""
    if abs(angle_deg) < 1e-6:
        return None                      # rule 1: no rotation, no crop
    cw, ch = largest_inscribed_rect(float(w), float(h), angle_deg)
    if cw <= 0 or ch <= 0:
        return None

    # Lightroom crops are normalised insets from each edge.
    dx = (1.0 - cw / float(w)) / 2.0
    dy = (1.0 - ch / float(h)) / 2.0
    return CropRect(top=round(dy, 6), left=round(dx, 6),
                    bottom=round(1.0 - dy, 6), right=round(1.0 - dx, 6),
                    angle=angle_deg)


def aspect_crop(w: int, h: int, target_ratio: float) -> Optional[CropRect]:
    """Centred crop to a target aspect ratio (width / height)."""
    if target_ratio <= 0 or w <= 0 or h <= 0:
        return None
    cur = w / float(h)
    if abs(cur - target_ratio) < 1e-4:
        return None
    if cur > target_ratio:               # too wide → trim the sides
        cw = target_ratio * h
        dx = (1.0 - cw / w) / 2.0
        return CropRect(top=0.0, left=round(dx, 6), bottom=1.0, right=round(1.0 - dx, 6))
    ch = w / target_ratio                # too tall → trim top and bottom
    dy = (1.0 - ch / h) / 2.0
    return CropRect(top=round(dy, 6), left=0.0, bottom=round(1.0 - dy, 6), right=1.0)


def crop_cuts_subject(crop: CropRect, w: int, h: int,
                      boxes: Sequence[Tuple[int, int, int, int]],
                      margin: float = 0.02) -> bool:
    """True when the crop would slice into a face box (with a small safety margin)."""
    if not boxes:
        return False
    x0 = (crop.left - margin) * w
    y0 = (crop.top - margin) * h
    x1 = (crop.right + margin) * w
    y1 = (crop.bottom + margin) * h
    for (bx, by, bw, bh) in boxes:
        if bx < x0 or by < y0 or (bx + bw) > x1 or (by + bh) > y1:
            return True
    return False


def area_kept(crop: Optional[CropRect]) -> float:
    """Fraction of the original frame the crop retains (1.0 when there's no crop)."""
    if crop is None:
        return 1.0
    return max(0.0, (crop.right - crop.left)) * max(0.0, (crop.bottom - crop.top))

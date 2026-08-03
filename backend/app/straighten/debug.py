"""Debug visualisation — renders what the estimators actually saw.

When a rotation looks wrong, this is how you find out WHY in one glance instead of
reading logs: green = the lines that voted, red = the lines that were rejected as
outliers, cyan = face boxes and their eye lines, yellow = the crop, plus a panel
listing each estimator's angle and confidence and the final decision.

Off by default (it costs a re-render and a disk write); enabled per-run from the
Settings panel.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .result import Estimate, StraightenResult

log = logging.getLogger("cullandedit.straighten.debug")

GREEN = (80, 220, 100)
RED = (60, 60, 235)
CYAN = (230, 200, 60)
YELLOW = (60, 220, 235)
WHITE = (245, 245, 245)
BLACK = (20, 20, 20)


def render(bgr: np.ndarray, result: StraightenResult, estimates: Dict[str, Estimate],
           segments: Optional[np.ndarray], faces: Sequence, out_path: Path,
           work_px: int = 900) -> Optional[str]:
    """Write the diagnostic overlay; return its path (None on failure)."""
    try:
        import cv2
    except Exception:
        return None

    try:
        img = bgr.copy()
        H, W = img.shape[:2]

        # Segments are in the working frame — scale them back up to the full image.
        if segments is not None and len(segments):
            scale = max(H, W) / float(work_px) if max(H, W) > work_px else 1.0
            centre = result.line_angle if result.line_angle is not None else 0.0
            for s in segments:
                x1, y1, x2, y2 = (float(v) * scale for v in s[:4])
                a = math.degrees(math.atan2(y2 - y1, x2 - x1))
                a = ((a + 90.0) % 180.0) - 90.0
                near_h, near_v = abs(a) <= 25.0, abs(abs(a) - 90.0) <= 25.0
                if not (near_h or near_v):
                    continue
                tilt = a if near_h else a - math.copysign(90.0, a)
                voted = abs(tilt - (-centre)) <= 1.5
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)),
                         GREEN if voted else RED, 2 if voted else 1, cv2.LINE_AA)

        for f in faces:
            x, y, w, h = f.box
            cv2.rectangle(img, (x, y), (x + w, y + h), CYAN, 2)
            # The eye line this face voted with.
            cy = y + int(h * 0.38)
            half = int(w * 0.45)
            dy = int(math.tan(math.radians(f.roll)) * half)
            cv2.line(img, (x + w // 2 - half, cy - dy), (x + w // 2 + half, cy + dy),
                     CYAN, 2, cv2.LINE_AA)

        if result.crop_rectangle:
            c = result.crop_rectangle
            cv2.rectangle(img, (int(c.left * W), int(c.top * H)),
                          (int(c.right * W), int(c.bottom * H)), YELLOW, 3)

        _panel(cv2, img, result, estimates)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return str(out_path)
    except Exception as e:
        log.warning("debug overlay failed: %s", e)
        return None


def _panel(cv2, img, result: StraightenResult, estimates: Dict[str, Estimate]) -> None:
    rows: List[str] = [
        f"scene    {result.scene_type}",
        f"face     {_fmt(estimates.get('face'))}",
        f"pose     {_fmt(estimates.get('pose'))}",
        f"lines    {_fmt(estimates.get('lines'))}",
        f"vp       {_fmt(estimates.get('vp'))}",
        "",
        f"fused    {result.rotation_angle:+.2f} deg @ {result.confidence:.0%}",
        f"applied  {result.applied_rotation:+.2f} deg",
        result.reason,
    ]
    scale = max(0.45, img.shape[1] / 1800.0 * 0.55)
    line_h = int(26 * scale / 0.55)
    pad = int(14 * scale / 0.55)
    box_w = int(max(len(r) for r in rows) * 11 * scale / 0.55) + pad * 2
    box_h = line_h * len(rows) + pad * 2

    overlay = img.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + box_h), BLACK, -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)

    y = pad + line_h
    for r in rows:
        cv2.putText(img, r, (pad * 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE,
                    1, cv2.LINE_AA)
        y += line_h


def _fmt(e: Optional[Estimate]) -> str:
    if e is None or not e.ok:
        return "--"
    return f"{e.angle:+6.2f} deg @ {e.confidence:.0%}"

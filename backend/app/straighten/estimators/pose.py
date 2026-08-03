"""Body-pose roll estimation (MediaPipe Pose).

Used when the face is hidden, turned away, or too small to read an eye line from —
a back-of-the-dress shot, a veil, a bowed head during a ceremony. The shoulder line
of a standing person is close to horizontal, so its tilt carries roll information.

It is deliberately a WEAK signal and gated hard:
  * people lean, dip and dance, so a single shoulder line proves little;
  * it costs ~40-80 ms/image, which is real money across a 5,000-image gallery.

So it only runs when the face estimator came back weak, and it is skipped entirely
when MediaPipe's .task model isn't installed (the module degrades, it never breaks).
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from ... import model_zoo
from ..result import Estimate

log = logging.getLogger("cullandedit.straighten.pose")

MAX_PLAUSIBLE_ROLL = 25.0
_LANDMARKER = None
_TRIED = False


def _landmarker():
    """Lazily build the MediaPipe PoseLandmarker; None when unavailable."""
    global _LANDMARKER, _TRIED
    if _TRIED:
        return _LANDMARKER
    _TRIED = True
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        path = model_zoo.path_for("pose_landmarker")
        if path is None or not path.exists():
            log.info("Pose model not installed — body-pose estimator disabled.")
            return None
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        _LANDMARKER = vision.PoseLandmarker.create_from_options(opts)
    except Exception as e:
        log.info("MediaPipe Pose unavailable (%s) — estimator disabled.", e)
        _LANDMARKER = None
    return _LANDMARKER


def available() -> bool:
    return _landmarker() is not None


def estimate_from_pose(bgr: np.ndarray) -> Estimate:
    """Roll from the shoulder line of the most prominent person."""
    lm = _landmarker()
    if lm is None:
        return Estimate()
    try:
        import cv2
        import mediapipe as mp
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = lm.detect(img)
    except Exception as e:
        log.debug("pose detect failed: %s", e)
        return Estimate()

    if not res or not res.pose_landmarks:
        return Estimate()
    pts = res.pose_landmarks[0]
    try:
        L, R = pts[11], pts[12]          # left / right shoulder
    except (IndexError, TypeError):
        return Estimate()

    vis = min(getattr(L, "visibility", 1.0), getattr(R, "visibility", 1.0))
    if vis < 0.6:
        return Estimate(detail={"reason": "shoulders not visible"})

    h, w = bgr.shape[:2]
    dx = (L.x - R.x) * w
    dy = (L.y - R.y) * h
    if abs(dx) < 1e-6:
        return Estimate()
    roll = math.degrees(math.atan2(dy, dx))
    roll = ((roll + 90.0) % 180.0) - 90.0
    if abs(roll) > MAX_PLAUSIBLE_ROLL:
        return Estimate(detail={"reason": "implausible shoulder tilt"})

    # Weak by construction: people lean. Visibility scales it, and we never let a
    # single shoulder line become authoritative.
    conf = float(np.clip(0.55 * vis, 0.0, 0.6))
    # The measured shoulder-line tilt IS the correction — see the note in lines.py.
    return Estimate(angle=roll, confidence=conf,
                    detail={"visibility": round(float(vis), 3)})

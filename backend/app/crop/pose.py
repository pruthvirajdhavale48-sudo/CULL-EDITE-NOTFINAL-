"""Body keypoints (RTMPose via rtmlib) — fast, and the key to not cropping through joints.

~46 ms/image and returns COCO-17 keypoints per person WITH a detector, so it gives us both
the person's bounds AND where their shoulders/elbows/wrists/knees/ankles are. That is
exactly what the spec's body-part protection (#5) needs: the crop edge must never pass
through a joint.

Degrades gracefully: if rtmlib isn't installed the crop engine just runs on faces +
saliency as before. The model is a process-wide singleton (building it is slow, inference
is cheap), loaded lazily on first use.
"""
from __future__ import annotations

import logging
import threading
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("cullandedit.crop.pose")

# COCO-17 indices.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# Joints the crop edge must not pass THROUGH. This is deliberately the subset whose cutting
# actually ruins a wedding photo — a chopped hand or chopped-off feet: WRISTS, KNEES,
# ANKLES. Shoulders and elbows are intentionally NOT here: chest-up and waist-up portraits
# crop through them all the time and look fine, so protecting them just makes the engine
# refuse good crops. Faces (0-4) are already protected by the face hard-reject.
PROTECTED = {
    L_WRIST: "wrist", R_WRIST: "wrist",
    L_KNEE: "knee", R_KNEE: "knee",
    L_ANKLE: "ankle", R_ANKLE: "ankle",
}
# The full joint set, for the softer "hands/feet visible" scoring bonus (not a hard reject).
ALL_LIMB_JOINTS = {L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
                   L_KNEE, R_KNEE, L_ANKLE, R_ANKLE}
KP_SCORE_MIN = 0.30          # a keypoint below this is not confidently visible

_lock = threading.Lock()
_model = None
_tried = False


def _get_model():
    global _model, _tried
    if _tried:
        return _model
    with _lock:
        if _tried:
            return _model
        _tried = True
        try:
            from rtmlib import Body
            _model = Body(mode="lightweight", backend="onnxruntime", device="cpu")
            log.info("RTMPose (rtmlib Body) loaded for body-part-aware cropping")
        except Exception as e:
            log.info("rtmlib unavailable (%s) — crop runs without keypoints", e)
            _model = None
        return _model


def available() -> bool:
    return _get_model() is not None


class Person:
    """One detected person's keypoints, in ANALYSIS pixels."""
    __slots__ = ("kpts", "scores")

    def __init__(self, kpts: np.ndarray, scores: np.ndarray):
        self.kpts = kpts           # (17, 2)
        self.scores = scores       # (17,)

    def visible(self, idx: int) -> Optional[Tuple[float, float]]:
        if self.scores[idx] >= KP_SCORE_MIN:
            return float(self.kpts[idx][0]), float(self.kpts[idx][1])
        return None

    def bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """Pixel bounds of ALL visible keypoints — the person's full extent."""
        vis = self.scores >= KP_SCORE_MIN
        if vis.sum() < 3:
            return None
        pts = self.kpts[vis]
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def core_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """The must-keep CORE: head-to-hips + arms (excludes knees/ankles).

        This is what the 'don't cut the subject' reject uses, so a clean waist-up crop is
        allowed — it keeps the core even though it excludes the legs. The legs and feet are
        protected separately by the wrist/knee/ankle joint reject, which permits a CLEAN
        exclusion but forbids cutting THROUGH a joint.
        """
        core = [0, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP]
        idx = [i for i in core if self.scores[i] >= KP_SCORE_MIN]
        if len(idx) < 3:
            return None
        pts = self.kpts[idx]
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))


def detect(bgr: np.ndarray) -> List[Person]:
    """People with keypoints, or [] when the model is unavailable / finds no one."""
    m = _get_model()
    if m is None:
        return []
    try:
        kpts, scores = m(bgr)          # (N,17,2), (N,17)
    except Exception as e:
        log.debug("pose detect failed: %s", e)
        return []
    out = []
    for i in range(len(kpts)):
        out.append(Person(np.asarray(kpts[i], dtype=np.float32),
                          np.asarray(scores[i], dtype=np.float32)))
    return out

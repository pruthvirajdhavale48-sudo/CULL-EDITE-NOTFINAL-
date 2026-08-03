"""RTMPose — body-pose analysis for culling (spec §2). Weight-gated.

Weights: put the RTMPose ONNX (17-keypoint COCO whole-body/body model, from OpenMMLab/MMDeploy)
in `models/rtmpose/`. Given an image (optionally a person box) it returns a `pose_report`:

  full_body / half_body      whether ankles / hips are in frame
  pose_confidence            mean keypoint confidence
  arm_visibility             elbows + wrists confidence
  leg_visibility             knees + ankles confidence
  body_orientation           shoulder-line angle (0 = facing camera, ±90 = profile)
  head_orientation           nose offset vs shoulder midpoint
  pose_score                 [0,1] composite

REJECT signals the culler can act on (spec §2): body heavily cropped, awkward pose, or an
extremely rotated body — surfaced as `should_reject` with the reason. Inert until weights land.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

from .._onnx import load_session
from ..config import get_config

# COCO-17 indices
NOSE, LSH, RSH, LHIP, RHIP, LKNEE, RKNEE, LANK, RANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
LELB, RELB, LWR, RWR = 7, 8, 9, 10


@dataclass
class PoseReport:
    pose_score: float
    full_body: bool
    half_body: bool
    pose_confidence: float
    arm_visibility: float
    leg_visibility: float
    body_orientation: float
    head_orientation: float
    should_reject: bool
    reject_reason: str

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class RTMPose:
    def __init__(self, device: str = "auto"):
        self.device = device or get_config().device
        self._sess = None
        self._tried = False

    def _session(self):
        if not self._tried:
            self._sess = load_session("rtmpose", self.device)
            self._tried = True
        return self._sess

    @property
    def available(self) -> bool:
        return self._session() is not None

    def predict(self, rgb: np.ndarray, box: Optional[Tuple[int, int, int, int]] = None
                ) -> Optional[PoseReport]:
        sess = self._session()
        if sess is None or rgb is None:
            return None
        try:
            kpts = self._infer(sess, rgb, box)           # (17,3): x,y,conf
            if kpts is None:
                return None
            return _analyse(kpts, rgb.shape[1], rgb.shape[0])
        except Exception:                                # noqa: BLE001
            return None

    def _infer(self, sess, rgb, box):
        import cv2
        inp = sess.get_inputs()[0]
        shp = inp.shape
        h = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) else 256
        w = int(shp[3]) if len(shp) == 4 and isinstance(shp[3], int) else 192
        img = rgb
        ox, oy, sx, sy = 0, 0, 1.0, 1.0
        if box:
            x, y, bw, bh = box
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(rgb.shape[1], int(x + bw)), min(rgb.shape[0], int(y + bh))
            if x1 > x0 and y1 > y0:
                img = rgb[y0:y1, x0:x1]; ox, oy = x0, y0
        sx, sy = img.shape[1] / w, img.shape[0] / h
        x = cv2.resize(img, (w, h)).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
        out = sess.run(None, {inp.name: x})
        return _decode_pose(out, w, h, sx, sy, ox, oy)


def _decode_pose(out, w, h, sx, sy, ox, oy):
    """Best-effort decode to (17,3) image-space keypoints from the common RTMPose export shapes
    (SimCC x/y logits, or Nx3 regressed). Returns None on an unrecognised layout."""
    arrs = [np.asarray(o) for o in out]
    # SimCC: two arrays (N,Wx) and (N,Hy)
    if len(arrs) >= 2 and arrs[0].ndim >= 2 and arrs[1].ndim >= 2:
        sx_logits = arrs[0][0] if arrs[0].ndim == 3 else arrs[0]
        sy_logits = arrs[1][0] if arrs[1].ndim == 3 else arrs[1]
        if sx_logits.shape[0] >= 17 and sy_logits.shape[0] >= 17:
            xs = sx_logits.argmax(1).astype(np.float32) / sx_logits.shape[1] * w
            ys = sy_logits.argmax(1).astype(np.float32) / sy_logits.shape[1] * h
            cf = (softmax_max(sx_logits) + softmax_max(sy_logits)) / 2
            k = np.stack([xs * sx + ox, ys * sy + oy, cf], 1)
            return k[:17]
    a = arrs[0]
    a = a[0] if a.ndim == 3 else a
    if a.ndim == 2 and a.shape[0] >= 17 and a.shape[1] >= 3:
        k = a[:17, :3].astype(np.float32)
        k[:, 0] = k[:, 0] * sx + ox; k[:, 1] = k[:, 1] * sy + oy
        return k
    return None


def softmax_max(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    p = e / (e.sum(1, keepdims=True) + 1e-8)
    return p.max(1)


def _vis(k, idxs, thr=0.35):
    return float(np.mean([1.0 if k[i, 2] > thr else 0.0 for i in idxs]))


def _analyse(k, W, H) -> PoseReport:
    conf = float(k[:, 2].mean())
    legs = _vis(k, [LKNEE, RKNEE, LANK, RANK])
    arms = _vis(k, [LELB, RELB, LWR, RWR])
    hips_in = _vis(k, [LHIP, RHIP]) > 0.5
    ankles_in = _vis(k, [LANK, RANK]) > 0.5
    full_body = ankles_in
    half_body = hips_in and not ankles_in

    # body orientation from the shoulder line
    if k[LSH, 2] > 0.3 and k[RSH, 2] > 0.3:
        dx = k[RSH, 0] - k[LSH, 0]; dy = k[RSH, 1] - k[LSH, 1]
        shoulder_w = np.hypot(dx, dy)
        body_orient = float(np.degrees(np.arctan2(dy, dx)))
        # near-profile: shoulder width collapses relative to torso height
        torso_h = abs(((k[LHIP, 1] + k[RHIP, 1]) / 2) - ((k[LSH, 1] + k[RSH, 1]) / 2)) + 1e-6
        profile = shoulder_w / (torso_h + 1e-6)
    else:
        body_orient, profile = 0.0, 1.0
    head_orient = 0.0
    if k[NOSE, 2] > 0.3 and k[LSH, 2] > 0.3 and k[RSH, 2] > 0.3:
        mid = (k[LSH, 0] + k[RSH, 0]) / 2
        head_orient = float((k[NOSE, 0] - mid) / (abs(k[RSH, 0] - k[LSH, 0]) + 1e-6) * 90)

    # cropped: a torso in frame but limbs cut at the edges
    heavily_cropped = (hips_in or _vis(k, [LSH, RSH]) > 0.5) and legs < 0.25 and not half_body
    extremely_rotated = profile < 0.35            # shoulders almost edge-on
    awkward = abs(head_orient) > 55 or abs(body_orient) > 35

    reject, reason = False, ""
    if heavily_cropped:
        reject, reason = True, "body heavily cropped"
    elif extremely_rotated:
        reject, reason = True, "extremely rotated body"
    elif awkward:
        reject, reason = True, "awkward pose"

    score = float(np.clip(0.35 * conf + 0.20 * arms + 0.20 * legs
                          + 0.15 * (1.0 - min(1.0, abs(body_orient) / 90))
                          + 0.10 * (1.0 - min(1.0, abs(head_orient) / 90)), 0.0, 1.0))
    if reject:
        score *= 0.4
    return PoseReport(score, full_body, half_body, conf, arms, legs, body_orient, head_orient,
                      reject, reason)


_M: Optional[RTMPose] = None


def pose_score(rgb: np.ndarray, box=None, device: str = "auto") -> Optional[float]:
    global _M
    if _M is None:
        _M = RTMPose(device)
    r = _M.predict(rgb, box)
    return r.pose_score if r else None

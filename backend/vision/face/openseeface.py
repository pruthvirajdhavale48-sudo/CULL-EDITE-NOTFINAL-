"""OpenSeeFace — eye openness / blink / gaze (spec §1). Weight-gated.

Weights: drop the OpenSeeFace landmark ONNX in `models/openseeface/` (e.g. `lm_model*.onnx` from
the OpenSeeFace release, which regresses 66 facial landmarks + a confidence). Until then this is
inert (`available` False) and the caller keeps using InsightFace's eye signal.

Given a face crop it returns the spec's structure:
    {eye_open_left, eye_open_right, blink_score, gaze_pitch, gaze_yaw, gaze_confidence}
computed from the eye-aspect-ratio of the eye landmarks and the head-geometry gaze estimate.
These are meant to be used ALONGSIDE (and to override) InsightFace's coarser eye state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from .._onnx import load_session
from ..config import get_config

_INPUT = 224                                             # OpenSeeFace landmark input size


@dataclass
class EyeGaze:
    eye_open_left: float
    eye_open_right: float
    blink_score: float                     # 1 = fully blinked/shut, 0 = wide open
    gaze_pitch: float                      # degrees, + = looking up
    gaze_yaw: float                        # degrees, + = looking right
    gaze_confidence: float

    def as_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def _ear(pts: np.ndarray) -> float:
    """Eye-aspect-ratio from 6 eye landmarks (Soukupová-Čech): vertical/horizontal extent."""
    if pts.shape[0] < 6:
        return 0.3
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3]) + 1e-6
    return float((a + b) / (2.0 * c))


class OpenSeeFace:
    def __init__(self, device: str = "auto"):
        self.device = device or get_config().device
        self._sess = None
        self._tried = False

    def _session(self):
        if not self._tried:
            self._sess = load_session("openseeface", self.device)
            self._tried = True
        return self._sess

    @property
    def available(self) -> bool:
        return self._session() is not None

    def predict(self, face_rgb: np.ndarray) -> Optional[EyeGaze]:
        """Eye/gaze for ONE face crop (RGB uint8), or None if the model isn't installed or the
        output can't be decoded (never raises — a landmark model must not fail a cull)."""
        sess = self._session()
        if sess is None or face_rgb is None:
            return None
        try:
            import cv2
            x = cv2.resize(face_rgb, (_INPUT, _INPUT)).astype(np.float32) / 255.0
            x = np.transpose(x, (2, 0, 1))[None]
            out = sess.run(None, {sess.get_inputs()[0].name: x})
            lms, conf = _decode_landmarks(out, _INPUT)
            if lms is None:
                return None
            # OpenSeeFace 66-pt layout: right eye 36–41, left eye 42–47.
            r_ear = _ear(lms[36:42]); l_ear = _ear(lms[42:48])
            r_open = float(np.clip((r_ear - 0.10) / 0.20, 0.0, 1.0))
            l_open = float(np.clip((l_ear - 0.10) / 0.20, 0.0, 1.0))
            blink = float(np.clip(1.0 - 0.5 * (r_open + l_open), 0.0, 1.0))
            yaw, pitch = _gaze_from_landmarks(lms, _INPUT)
            return EyeGaze(l_open, r_open, blink, pitch, yaw, float(conf))
        except Exception:                                # noqa: BLE001
            return None


def _decode_landmarks(out, size):
    """Best-effort decode of the OpenSeeFace output into (66,2) pixel landmarks + confidence.
    Handles the common (heatmap) and (regressed Nx2/Nx3) export shapes; returns (None, 0) on an
    unrecognised layout so the caller falls back rather than trusting garbage."""
    a = np.asarray(out[0])
    conf = float(np.asarray(out[1]).mean()) if len(out) > 1 else 0.9
    a = a[0] if a.ndim >= 3 and a.shape[0] == 1 else a
    if a.ndim == 2 and a.shape[1] in (2, 3) and a.shape[0] >= 60:
        pts = a[:, :2].astype(np.float32)
        if pts.max() <= 1.5:
            pts = pts * size
        return pts, conf
    if a.ndim == 3 and a.shape[0] >= 60:                 # heatmaps (N,H,W) -> argmax per map
        n, h, w = a.shape
        pts = np.zeros((n, 2), np.float32)
        for i in range(n):
            yx = np.unravel_index(int(a[i].argmax()), (h, w))
            pts[i] = (yx[1] / w * size, yx[0] / h * size)
        return pts, conf
    return None, 0.0


def _gaze_from_landmarks(lms, size):
    """Coarse gaze from head geometry: nose offset vs eye midpoint (yaw) and vs eye-line (pitch),
    in degrees. Adequate as a 'looking at camera?' cue; a dedicated iris model can replace it."""
    eyes = lms[[36, 39, 42, 45]].mean(axis=0)
    nose = lms[30] if lms.shape[0] > 30 else lms.mean(axis=0)
    dx = (nose[0] - eyes[0]) / size
    dy = (nose[1] - eyes[1]) / size
    return float(np.clip(dx * 180, -60, 60)), float(np.clip(-dy * 180 + 0, -60, 60))


def eye_gaze(face_rgb: np.ndarray, device: str = "auto") -> Optional[EyeGaze]:
    return OpenSeeFace(device).predict(face_rgb)

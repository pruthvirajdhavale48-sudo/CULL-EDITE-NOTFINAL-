"""STEP 1 — face detection with landmarks (RetinaFace-family).

Uses InsightFace (SCRFD/RetinaFace detector + 5/68 landmarks + pose), which is already installed;
falls back to OpenCV's YuNet if InsightFace is unavailable. Returns one Face per detected subject
with box, key landmarks, and coarse region boxes (eyes/nose/mouth/jaw) derived from the landmarks.
Supports multiple faces.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .models import ModelBundle

log = logging.getLogger("retouch.face_detector")


@dataclass
class Face:
    box: Tuple[int, int, int, int]                 # x, y, w, h
    score: float = 1.0
    kps5: Optional[np.ndarray] = None              # 5x2: r-eye, l-eye, nose, r-mouth, l-mouth
    landmarks68: Optional[np.ndarray] = None       # 68x2 if available
    regions: dict = field(default_factory=dict)    # 'eyes','nose','mouth','jaw' -> (x,y,w,h)


def _regions_from_kps(box, kps5) -> dict:
    """Coarse feature boxes from the 5 landmarks — used to protect eyes/lips during retouch."""
    x, y, w, h = box
    reg = {}
    if kps5 is not None and len(kps5) >= 5:
        (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = kps5[:5]
        ew = max(8, w * 0.18)
        reg["eyes"] = (int(min(rex, lex) - ew), int(min(rey, ley) - ew * 0.6),
                       int(abs(lex - rex) + 2 * ew), int(ew * 1.2))
        reg["nose"] = (int(nx - w * 0.12), int(min(rey, ley)), int(w * 0.24), int(ny - min(rey, ley) + h * 0.05))
        reg["mouth"] = (int(min(rmx, lmx) - w * 0.06), int(min(rmy, lmy) - h * 0.04),
                        int(abs(lmx - rmx) + w * 0.12), int(h * 0.14))
    reg["jaw"] = (int(x), int(y + h * 0.55), int(w), int(h * 0.5))
    return reg


class FaceDetector:
    def __init__(self, models: ModelBundle, min_score: float = 0.5):
        self.models = models
        self.min_score = min_score

    def detect(self, image_rgb: np.ndarray) -> List[Face]:
        app = self.models.detector()
        if app is not None:
            try:
                import cv2
                bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                out = []
                for f in app.get(bgr):
                    if float(f.det_score) < self.min_score:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in f.bbox]
                    box = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
                    kps = np.asarray(f.kps, np.float32) if f.kps is not None else None
                    lm68 = np.asarray(f.landmark_2d_106, np.float32) if getattr(f, "landmark_2d_106", None) is not None else None
                    out.append(Face(box=box, score=float(f.det_score), kps5=kps,
                                    landmarks68=lm68, regions=_regions_from_kps(box, kps)))
                if out:
                    return out
            except Exception as e:  # noqa: BLE001
                log.warning("InsightFace detect failed (%s) — fallback", e)
        return self._fallback(image_rgb)

    def _fallback(self, image_rgb: np.ndarray) -> List[Face]:
        """OpenCV YuNet fallback (box + 5 landmarks), else Haar cascade (box only)."""
        import cv2
        h, w = image_rgb.shape[:2]
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        try:
            from . import config
            ypath = config.MODELS_DIR / "detect" / "face_detection_yunet_2023mar.onnx"
            if ypath.is_file():
                det = cv2.FaceDetectorYN_create(str(ypath), "", (0, 0), 0.6, 0.3, 5000)
                det.setInputSize((w, h))
                _, faces = det.detect(bgr)
                out = []
                if faces is not None:
                    for f in faces:
                        box = tuple(int(v) for v in f[:4])
                        kps = np.asarray(f[4:14], np.float32).reshape(5, 2)
                        out.append(Face(box=box, score=float(f[14]), kps5=kps,
                                        regions=_regions_from_kps(box, kps)))
                if out:
                    return out
        except Exception as e:  # noqa: BLE001
            log.info("YuNet fallback failed (%s)", e)
        try:
            cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return [Face(box=tuple(int(v) for v in b), regions=_regions_from_kps(tuple(b), None))
                    for b in cas.detectMultiScale(gray, 1.1, 5)]
        except Exception:  # noqa: BLE001
            return []

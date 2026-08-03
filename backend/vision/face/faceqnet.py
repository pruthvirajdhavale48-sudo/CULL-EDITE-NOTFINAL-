"""FaceQNet — learned face sharpness / quality regression (spec §5). Weight-gated.

Weights: put the FaceQNet ONNX in `models/faceqnet/`. It regresses a single quality score in
[0,1] from a face crop (trained on ICAO-style quality labels — sharpness, exposure, pose). We
expose it as `sharp_face_score`, meant to be COMBINED with SER-FIQ (spec §5): a face is trusted
only when both agree it is good. Inert (None) until the weight is present.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .._onnx import load_session
from ..config import get_config

_INPUT = 224


class FaceQNet:
    def __init__(self, device: str = "auto"):
        self.device = device or get_config().device
        self._sess = None
        self._tried = False

    def _session(self):
        if not self._tried:
            self._sess = load_session("faceqnet", self.device)
            self._tried = True
        return self._sess

    @property
    def available(self) -> bool:
        return self._session() is not None

    def score(self, face_rgb: np.ndarray) -> Optional[float]:
        sess = self._session()
        if sess is None or face_rgb is None:
            return None
        try:
            import cv2
            inp = sess.get_inputs()[0]
            size = int(inp.shape[2]) if len(inp.shape) == 4 and isinstance(inp.shape[2], int) else _INPUT
            x = cv2.resize(face_rgb, (size, size)).astype(np.float32) / 255.0
            x = np.transpose(x, (2, 0, 1))[None]
            out = float(np.asarray(sess.run(None, {inp.name: x})[0]).reshape(-1)[0])
            return float(np.clip(out / 100.0 if out > 1.5 else out, 0.0, 1.0))
        except Exception:                                # noqa: BLE001
            return None


def combine_face_quality(serfiq: Optional[float], faceqnet: Optional[float]) -> Optional[float]:
    """Spec §5: combine SER-FIQ with FaceQNet. Uses whichever are present; both -> their mean."""
    vals = [v for v in (serfiq, faceqnet) if v is not None]
    return float(np.mean(vals)) if vals else None


_M: Optional[FaceQNet] = None


def sharp_face_score(face_rgb: np.ndarray, device: str = "auto") -> Optional[float]:
    global _M
    if _M is None:
        _M = FaceQNet(device)
    return _M.score(face_rgb)

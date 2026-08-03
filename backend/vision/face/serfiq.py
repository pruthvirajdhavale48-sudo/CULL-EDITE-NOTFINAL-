"""SER-FIQ — no-reference face image quality (spec §4). Weight-gated.

Weights: put the SER-FIQ / face-embedding ONNX in `models/serfiq/`. SER-FIQ measures quality as
the STABILITY of a face's embedding under stochastic (dropout) forward passes — a sharp, well-lit,
frontal face embeds consistently; a blurry/compressed/tiny/occluded face does not. We approximate
that with T stochastic passes and score 1 - mean_pairwise_embedding_distance.

Returns `face_quality_score` in [0,1] per face. Inert (None) until the weight is present, so the
existing detector's face handling is unchanged.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .._onnx import load_session
from ..config import get_config

_INPUT = 112                                             # ArcFace-style face size


class SERFIQ:
    def __init__(self, device: str = "auto", passes: int = 5):
        self.device = device or get_config().device
        self.passes = passes
        self._sess = None
        self._tried = False

    def _session(self):
        if not self._tried:
            self._sess = load_session("serfiq", self.device)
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
            x = cv2.resize(face_rgb, (_INPUT, _INPUT)).astype(np.float32)
            x = ((x - 127.5) / 128.0).transpose(2, 0, 1)[None]
            name = sess.get_inputs()[0].name
            embs = []
            for _ in range(max(2, self.passes)):
                e = np.asarray(sess.run(None, {name: x})[0]).reshape(-1)
                embs.append(e / (np.linalg.norm(e) + 1e-8))
            embs = np.stack(embs)
            # mean pairwise cosine distance; low variance (stable) => high quality
            sims = embs @ embs.T
            iu = np.triu_indices(len(embs), k=1)
            mean_dist = float(1.0 - sims[iu].mean()) if iu[0].size else 0.0
            return float(np.clip(1.0 - mean_dist * 4.0, 0.0, 1.0))
        except Exception:                                # noqa: BLE001
            return None


_M: Optional[SERFIQ] = None


def face_quality_score(face_rgb: np.ndarray, device: str = "auto") -> Optional[float]:
    global _M
    if _M is None:
        _M = SERFIQ(device)
    return _M.score(face_rgb)

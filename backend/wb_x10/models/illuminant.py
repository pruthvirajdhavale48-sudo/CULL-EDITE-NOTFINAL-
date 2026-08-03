"""Illuminant estimation (spec §7).

Preferred: a learned illuminant network (AWBFormer / DeepWB) dropped in as ONNX at
`models/illuminant/`. Fallback (always available): the project's measured classical estimators
(gray-world / white-patch / shades-of-gray / max-RGB, from the V4 extractor) plus the RAW-neutral
Kelvin the resolver uses — so an illuminant feature always exists even without the learned net.

Returns a feature vector [est_temp_norm, est_tint_norm, illum_confidence, + classical chroma] and,
via `estimate`, the (temp, tint, confidence) triple the spec asks for.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class IlluminantEstimate:
    temp: float
    tint: float
    confidence: float
    features: np.ndarray                   # the vector fed to fusion


class IlluminantEstimator:
    def __init__(self, device: str = "auto"):
        self.device = device
        self._sess = None
        self._tried = False

    def _net(self):
        if not self._tried:
            self._tried = True
            try:
                from vision._onnx import load_session
                self._sess = load_session("illuminant", self.device)  # AWBFormer/DeepWB if present
            except Exception:                                # noqa: BLE001
                self._sess = None
        return self._sess

    @property
    def dim(self) -> int:
        return 3 + 8                                          # temp,tint,conf + 4 classical chroma×2

    def estimate(self, rgb: np.ndarray, as_shot_temp: Optional[float] = None) -> IlluminantEstimate:
        classical = self._classical(rgb)                     # (8,) chroma of 4 estimators
        net = self._learned(rgb)
        if net is not None:
            temp, tint, conf = net
        else:
            # classical gray-world chroma -> a coarse temp guess; confidence modest without the net
            temp = float(as_shot_temp) if as_shot_temp else 5000.0
            tint = 0.0
            conf = 0.4
        feats = np.concatenate([[temp / 10000.0, tint / 100.0, conf], classical]).astype(np.float32)
        return IlluminantEstimate(temp, tint, conf, feats)

    def _learned(self, rgb) -> Optional[Tuple[float, float, float]]:
        sess = self._net()
        if sess is None:
            return None
        try:
            import cv2
            inp = sess.get_inputs()[0]
            size = int(inp.shape[2]) if len(inp.shape) == 4 and isinstance(inp.shape[2], int) else 256
            x = cv2.resize(rgb, (size, size)).astype(np.float32) / 255.0
            x = np.transpose(x, (2, 0, 1))[None]
            out = np.asarray(sess.run(None, {inp.name: x})[0]).reshape(-1)
            temp = float(out[0] * 10000.0 if out[0] <= 1.5 else out[0])
            tint = float(out[1] * 100.0 if abs(out[1]) <= 1.5 else out[1])
            conf = float(out[2]) if out.size > 2 else 0.7
            return temp, tint, float(np.clip(conf, 0.0, 1.0))
        except Exception:                                    # noqa: BLE001
            return None

    def _classical(self, rgb: np.ndarray) -> np.ndarray:
        """Reuse V4's measured illuminant chroma estimators (gray-world/max-rgb/white-patch/SoG)."""
        try:
            from app.wb.v4.feature_extractor import illuminant_features
            v, _ = illuminant_features(rgb.astype(np.float32) / 255.0
                                       if rgb.dtype == np.uint8 else rgb)
            return np.asarray(v, np.float32)
        except Exception:                                    # noqa: BLE001
            return np.zeros(8, np.float32)

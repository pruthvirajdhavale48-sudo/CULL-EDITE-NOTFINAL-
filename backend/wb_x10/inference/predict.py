"""Single-frame / batch WB inference (spec §14).

`X10Predictor` loads a trained checkpoint and turns a decoded RGB frame (+ as-shot anchor +
optional EXIF) into Temperature / Tint / Confidence. It extracts the SAME modality features the
trainer used (DINOv2, SigLIP2, metadata, skin, illuminant), runs the fusion model, un-standardises
to Kelvin/tint, and applies `blend_with_camera` so a low-confidence prediction is pulled back
toward the camera's as-shot WB (spec §9). Every prediction is logged per spec §14.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..models.dinov2 import DINOv2Features
from ..models.fusion_model import MODALITIES
from ..models.illuminant import IlluminantEstimator
from ..models.siglip2 import SigLIP2Features
from ..models.wb_head import blend_with_camera
from ..training.trainer import X10Model

log = logging.getLogger("wb_x10.inference")


@dataclass
class PredictionResult:
    temp: float                 # Kelvin (as-shot + predicted delta)
    tint: float
    confidence: float           # 0..1
    temp_delta: float           # raw model output (delta from as-shot)
    as_shot_temp: float
    blended: bool               # True if pulled toward as-shot by low confidence

    def as_dict(self) -> dict:
        return {"temp": round(self.temp), "tint": round(self.tint, 1),
                "confidence": round(self.confidence, 3), "temp_delta": round(self.temp_delta),
                "as_shot_temp": round(self.as_shot_temp), "blended": self.blended}


class X10Predictor:
    def __init__(self, model: X10Model, device: str = "auto"):
        self.model = model
        cfg = model.cfg.encoder
        self.dino = DINOv2Features(cfg.dinov2_id, device) if cfg.use_dinov2 else None
        self.sig = SigLIP2Features(cfg.siglip2_id, device) if cfg.use_siglip2 else None
        self.illum = IlluminantEstimator(device)

    @classmethod
    def load(cls, ckpt: Path, device: str = "auto") -> "X10Predictor":
        return cls(X10Model.load(ckpt), device)

    # --- feature extraction for a single decoded RGB frame (mirrors preprocessing.build_dataset) ---
    def _features(self, rgb: np.ndarray, as_shot_temp: float, exif: Optional[dict]) -> tuple:
        from app.wb.v4.dataset import _face_boxes
        from app.wb.v4.feature_extractor import face_features
        from ..dataset.metadata import read_metadata
        boxes = _face_boxes(rgb, 0.6)
        skin, _ = face_features(rgb.astype(np.float32) / 255.0, boxes)
        rec = dict(exif or {}); rec.setdefault("as_shot_temp_k", as_shot_temp)
        meta = read_metadata(rec)
        il = self.illum.estimate(rgb, as_shot_temp).features
        feats = {"metadata": np.asarray(meta.vector, np.float32),
                 "skin": np.asarray(skin, np.float32), "illuminant": np.asarray(il, np.float32)}
        mask = {"metadata": 1.0, "skin": 1.0 if any(skin) else 0.0, "illuminant": 1.0}
        dv = self.dino.embed([rgb])[0] if (self.dino and self.dino.available) else None
        sv = self.sig.embed([rgb])[0] if (self.sig and self.sig.available) else None
        feats["dinov2"] = dv if dv is not None else np.zeros(self.model.feature_dims["dinov2"], np.float32)
        mask["dinov2"] = 1.0 if dv is not None else 0.0
        feats["siglip2"] = sv if sv is not None else np.zeros(self.model.feature_dims["siglip2"], np.float32)
        mask["siglip2"] = 1.0 if sv is not None else 0.0
        return feats, mask

    def predict_rgb(self, rgb: np.ndarray, as_shot_temp: float, camera: Optional[str] = None,
                    as_shot_tint: float = 0.0, exif: Optional[dict] = None) -> PredictionResult:
        from ..dataset.preprocessing import X10Sample
        feats, mask = self._features(rgb, as_shot_temp, exif)
        s = X10Sample(feats, mask, camera, 0.0, 0.0, float(as_shot_temp), "")
        out = self.model.predict([s])[0]                    # temp_delta, tint, confidence
        temp_delta, tint, conf = float(out[0]), float(out[1]), float(out[2])
        raw_temp = as_shot_temp + temp_delta
        bt, btint = blend_with_camera(raw_temp, tint, conf, as_shot_temp, as_shot_tint)
        res = PredictionResult(bt, btint, conf, temp_delta, float(as_shot_temp),
                               blended=(bt != raw_temp))
        log.info("wb_x10 predict cam=%s %s", camera, res.as_dict())     # spec §14
        return res

    def predict_raw(self, raw_path: Path, as_shot_temp: float, camera: Optional[str] = None,
                    as_shot_tint: float = 0.0, exif: Optional[dict] = None) -> Optional[PredictionResult]:
        from ..dataset.raw_loader import load_raw_linear, to_uint8_for_encoders
        lin = load_raw_linear(raw_path)
        if lin is None:
            log.warning("wb_x10: could not load RAW %s", raw_path)
            return None
        rgb = to_uint8_for_encoders(lin)
        return self.predict_rgb(rgb, as_shot_temp, camera, as_shot_tint, exif)

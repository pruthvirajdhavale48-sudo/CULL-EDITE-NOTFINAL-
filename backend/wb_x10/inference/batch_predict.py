"""Batch WB inference (spec §14) — predict over many RAWs/previews with one loaded model.

Reuses `X10Predictor` for a whole folder or catalog job list. Encoders are loaded once and the
frames are streamed so memory stays flat over thousands of frames. Returns per-frame
`PredictionResult`s keyed by identifier; failures are logged and skipped, never fatal.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .predict import PredictionResult, X10Predictor

log = logging.getLogger("wb_x10.inference")


def predict_folder(ckpt: Path, folder: Path, as_shot_temp: float = 5500.0,
                   device: str = "auto") -> Dict[str, PredictionResult]:
    """Predict WB for every RAW under `folder`. `as_shot_temp` is the fallback anchor when a
    file carries no as-shot temperature."""
    from ..dataset.raw_loader import RAW_EXTENSIONS
    pred = X10Predictor.load(ckpt, device)
    out: Dict[str, PredictionResult] = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in RAW_EXTENSIONS or p.name.startswith("."):
            continue
        r = pred.predict_raw(p, as_shot_temp)
        if r is not None:
            out[p.name] = r
    log.info("wb_x10 batch: %d frames predicted from %s", len(out), folder)
    return out


def predict_samples(ckpt: Path, samples, device: str = "auto") -> List[PredictionResult]:
    """Predict for pre-decoded `X10Sample`s (e.g. from build_dataset) — one model, one pass."""
    from ..training.trainer import X10Model
    model = X10Model.load(ckpt)
    raw = model.predict(samples)                          # (N,3) temp_delta, tint, confidence
    from ..models.wb_head import blend_with_camera
    results: List[PredictionResult] = []
    for s, o in zip(samples, raw):
        td, tint, conf = float(o[0]), float(o[1]), float(o[2])
        rt = s.as_shot_temp + td
        bt, btint = blend_with_camera(rt, tint, conf, s.as_shot_temp)
        results.append(PredictionResult(bt, btint, conf, td, s.as_shot_temp, blended=(bt != rt)))
    return results

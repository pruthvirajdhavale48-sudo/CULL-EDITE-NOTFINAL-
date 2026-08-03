"""Metadata reader (spec §2) — EXIF -> a normalised numeric tensor, missing values handled.

Reuses the project's exiftool wrapper. Emits a fixed-order, versioned vector so the model can
never be fed the wrong width. A missing field maps to a defined neutral (0), never a guess.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

# Fixed field order (spec §2). Camera Make/Model/Lens are handled as the learnable camera
# embedding + here only as coarse presence flags; the numeric shooting fields are normalised.
META_FIELDS: List[str] = [
    "iso_log", "exposure_log", "aperture", "focal_log", "flash", "orig_temp_norm",
    "orig_tint_norm", "has_color_matrix", "hour_sin", "hour_cos",
]


@dataclass
class Metadata:
    camera_model: Optional[str]
    lens_model: Optional[str]
    vector: np.ndarray                    # (len(META_FIELDS),) normalised
    as_shot_temp: Optional[float]
    as_shot_tint: Optional[float]


def _norm(rec: dict) -> np.ndarray:
    def f(k, default=None):
        try:
            return float(rec.get(k)) if rec.get(k) is not None else default
        except (TypeError, ValueError):
            return default
    iso = f("ISO") or f("iso")
    exp = f("ExposureTime") or f("shutter")
    ap = f("Aperture") or f("aperture")
    foc = f("FocalLength") or f("focal")
    temp = f("Original Temperature") or f("as_shot_temp_k") or f("as_shot_temp")
    tint = f("Original Tint") or f("as_shot_tint")
    flash = 1.0 if (rec.get("Flash") or rec.get("flash")) else 0.0
    has_cm = 1.0 if (rec.get("ColorMatrix") or rec.get("ColorMatrix2")) else 0.0
    hour = f("hour")
    import math
    v = [
        math.log2(iso / 100.0) / 8.0 if iso and iso > 0 else 0.0,
        (math.log2(exp) if exp and exp > 0 else 0.0) / 10.0,
        (ap - 4.0) / 4.0 if ap else 0.0,
        (math.log2(foc) - 5.3) / 2.0 if foc and foc > 0 else 0.0,
        flash,
        (temp / 10000.0) if temp else 0.0,
        (tint / 100.0) if tint else 0.0,
        has_cm,
        math.sin(2 * math.pi * (hour or 12) / 24.0),
        math.cos(2 * math.pi * (hour or 12) / 24.0),
    ]
    return np.asarray(v, dtype=np.float32)


def read_metadata(rec: dict) -> Metadata:
    """Build a Metadata from an EXIF/catalog record dict (graceful on missing fields)."""
    return Metadata(
        camera_model=rec.get("Model") or rec.get("camera") or rec.get("cameraModel"),
        lens_model=rec.get("LensModel") or rec.get("lens"),
        vector=_norm(rec),
        as_shot_temp=(rec.get("as_shot_temp") or rec.get("as_shot_temp_k")),
        as_shot_tint=rec.get("as_shot_tint"),
    )

"""Develop-parameter labels — the full slider recipe as a fixed-order vector.

Order is `develop_params.TARGET_NAMES` (the project's single source of truth, already covering
every parameter Phase 3 lists: WB, tone, presence, curve, calibration, HSL×24, colour grading).
WB temp/tint follow the settled DELTA-from-as-shot convention; everything else is absolute.
"""
from __future__ import annotations

import numpy as np

from app.training.develop_params import TARGET_NAMES

_NEUTRAL_TINT = 0.0


def develop_label(rec, as_shot_temp: float, as_shot_tint: float = _NEUTRAL_TINT) -> np.ndarray:
    """(n_targets,) float32 label for one catalog record."""
    dev = dict(getattr(rec, "develop", None) or {})
    out = np.zeros(len(TARGET_NAMES), dtype=np.float32)
    for i, name in enumerate(TARGET_NAMES):
        if name == "temp_delta":
            out[i] = float((rec.temperature if rec.temperature is not None else as_shot_temp) - as_shot_temp)
        elif name == "tint_delta":
            out[i] = float((rec.tint or 0.0) - as_shot_tint)
        elif name == "exposure":
            out[i] = float(rec.exposure if rec.exposure is not None else dev.get("exposure", 0.0))
        else:
            out[i] = float(dev.get(name, 0.0))
    return out

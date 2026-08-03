"""Phase-2 extra scene features not already covered by the V4 extractor.

These are cheap, deterministic heuristics computed from the preview + metadata: they describe
the SCENE so the regressor can condition its recipe on it (a golden-hour outdoor portrait is
graded differently from an indoor reception). Every value is bounded and named, so a disabled
or missing input contributes a defined 0, never a NaN.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

NamedVec = Tuple[np.ndarray, List[str]]

_NAMES = ["extra_white_pct", "extra_black_pct", "extra_sky_pct", "extra_indoor_score",
          "extra_outdoor_score", "extra_golden_hour", "extra_flash_scene",
          "extra_aspect", "extra_is_portrait", "extra_mean_sat", "extra_warm_ratio"]


def edit_extra_features(rgb: np.ndarray, meta: Optional[dict] = None) -> NamedVec:
    meta = meta or {}
    h, w = rgb.shape[:2]
    rgb8 = rgb.astype(np.uint8)
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    lum = (0.299 * rgb8[..., 0] + 0.587 * rgb8[..., 1] + 0.114 * rgb8[..., 2]) / 255.0

    white_pct = float(((lum > 0.9) & (S < 0.15)).mean())
    black_pct = float((lum < 0.06).mean())

    # Sky: blue-ish, bright, low-saturation-ish pixels concentrated in the TOP third.
    top = slice(0, max(1, h // 3))
    hue_top, sat_top, val_top = H[top], S[top], V[top]
    sky_mask = (hue_top > 90) & (hue_top < 140) & (val_top > 0.4) & (sat_top > 0.1)
    sky_pct = float(sky_mask.mean()) * (h / (3.0 * h))  # fraction of whole frame ~ top third
    sky_pct = float(np.clip(sky_mask.sum() / (h * w + 1e-6), 0.0, 1.0))

    warm_ratio = float((rgb8[..., 0].mean() + 1) / (rgb8[..., 2].mean() + 1))   # R/B
    mean_sat = float(S.mean())

    # Indoor / outdoor: outdoor tends brighter, more sky, cooler-neutral daylight; indoor
    # warmer + darker. A soft score in [0,1] each (not mutually exclusive by construction).
    as_shot_k = float(meta.get("as_shot_temp_k") or 0.0)
    outdoor = 0.4 * min(1.0, sky_pct * 6) + 0.3 * min(1.0, lum.mean() * 1.4) + \
        0.3 * (1.0 if 4800 <= as_shot_k <= 7500 else 0.3)
    indoor = 1.0 - outdoor
    outdoor = float(np.clip(outdoor, 0.0, 1.0))
    indoor = float(np.clip(indoor, 0.0, 1.0))

    # Golden hour: warm cast (R>>B) + moderate brightness + some sky, or a warm as-shot temp.
    warm = np.clip((warm_ratio - 1.0) / 0.4, 0.0, 1.0)
    golden = 0.6 * warm + 0.2 * min(1.0, sky_pct * 6) + 0.2 * (1.0 if 2800 <= as_shot_k <= 4200 else 0.2)
    golden = float(np.clip(golden * (1.0 if lum.mean() > 0.25 else 0.5), 0.0, 1.0))

    flash = 1.0 if meta.get("flash") else 0.0
    aspect = float(w / (h + 1e-6))
    is_portrait = 1.0 if h > w else 0.0

    vals = np.array([white_pct, black_pct, sky_pct, indoor, outdoor, golden, flash,
                     np.clip(aspect, 0.2, 5.0), is_portrait, mean_sat,
                     np.clip((warm_ratio - 1.0), -1.0, 1.0)], dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return vals, list(_NAMES)

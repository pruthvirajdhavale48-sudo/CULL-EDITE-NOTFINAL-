"""Turn the raw network output into the four requested products (STEP 5, 7).

  • alpha       : soft matte, float32 in [0,1], at the SOURCE resolution (fine hair preserved)
  • hair_mask   : the fractional/wispy region (0.05<a<0.95) — the semi-transparent hair edge, the
                  most useful signal for downstream stray-hair / inpainting work
  • binary      : alpha > confidence_threshold (solid foreground)
  • confidence  : |2a-1| — high where the matte is definitive, low in the uncertain hair band
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HairMatteResult:
    alpha: np.ndarray          # float32 [H,W] in [0,1]
    hair_mask: np.ndarray      # bool [H,W] — semi-transparent hair-edge band
    binary: np.ndarray         # bool [H,W]
    confidence: np.ndarray     # float32 [H,W] in [0,1]
    size: tuple                # (H, W) source size
    device: str
    infer_ms: float
    model_kind: str


def pick_alpha(out):
    """Normalise any P3M output form to one [0,1] alpha tensor: a lone tensor (trained export), a
    dict with 'alpha', or P3M-Net's tuple of heads (pick the crispest 1-channel [0,1] head)."""
    import torch
    if isinstance(out, dict):
        if "alpha" in out:
            return out["alpha"]
        out = list(out.values())
    if torch.is_tensor(out):
        return out
    cands = []
    for o in (out if isinstance(out, (list, tuple)) else [out]):
        if torch.is_tensor(o) and o.dim() == 4 and o.shape[1] == 1:
            mn, mx = float(o.min()), float(o.max())
            if -0.01 <= mn and mx <= 1.01:
                soft = float(((o > 0.05) & (o < 0.95)).float().mean())
                cands.append((soft, o))
    if not cands:
        raise ValueError("no [0,1] alpha head in model output")
    cands.sort(key=lambda c: c[0])
    return cands[0][1]


def upsample_alpha(alpha_small: np.ndarray, source_rgb: np.ndarray, refine: bool) -> np.ndarray:
    """Resize the low-res alpha back to the source size. When `refine`, use a guided filter with the
    full-res image as guide so hair edges stay crisp (edge-aware upsampling); else bilinear."""
    import cv2
    h, w = source_rgb.shape[:2]
    a = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    if not refine:
        return np.clip(a, 0, 1).astype(np.float32)
    try:
        guide = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
        radius = max(2, int(0.004 * max(h, w)))
        a = cv2.ximgproc.guidedFilter(guide, a.astype(np.float32), radius, 1e-4)
    except Exception:  # noqa: BLE001 — opencv-contrib not present: joint bilateral fallback
        try:
            a = cv2.bilateralFilter(a.astype(np.float32), d=5, sigmaColor=0.1, sigmaSpace=5)
        except Exception:  # noqa: BLE001
            pass
    return np.clip(a, 0, 1).astype(np.float32)


def build_result(alpha: np.ndarray, conf_thr: float, device: str, infer_ms: float,
                 kind: str) -> HairMatteResult:
    alpha = np.clip(alpha, 0, 1).astype(np.float32)
    hair_mask = (alpha > 0.05) & (alpha < 0.95)          # the wispy transition band
    binary = alpha > float(conf_thr)
    confidence = np.abs(2.0 * alpha - 1.0).astype(np.float32)
    return HairMatteResult(alpha=alpha, hair_mask=hair_mask, binary=binary, confidence=confidence,
                           size=alpha.shape[:2], device=device, infer_ms=infer_ms, model_kind=kind)

"""Layer 3 — pixel refinement (REQUIRED, not optional).

This is the layer that catches camera AWB errors the metadata/style model cannot
see. It runs on the embedded CR3 JPEG preview and produces a temp/tint DELTA:

  - With faces: sample skin regions (BiSeNet parsing via model_zoo; heuristic
    YCbCr skin mask as fallback), measure how far the skin chroma sits from a
    calibrated skin-tone locus, and convert that offset into a temp/tint delta.
  - Without faces: gray-world fallback on the whole frame.

SIGN CONVENTION (Lightroom Temperature slider): HIGHER Kelvin renders WARMER.
So a too-BLUE (outdoor) frame yields a POSITIVE temp delta (warms it) and a
too-WARM (indoor) frame yields a NEGATIVE temp delta (cools it). This is asserted
by the regression tests on the TJSD fixtures.

Every adjustment is returned with before/after values for the debug report.
The blend + clamp happens in resolver.py; this module only measures.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .. import model_zoo

log = logging.getLogger("cullandedit.layer3")

# Calibrated neutral skin locus in normalized RGB (r/(r+g+b), etc.). A typical
# well-white-balanced Caucasian/medium skin sits slightly red-of-gray, warm.
SKIN_LOCUS = np.array([0.375, 0.33, 0.295], dtype=np.float32)

# Gains converting a chroma imbalance into slider units. Tuned so a strong cast
# yields a few-hundred-Kelvin correction (kept well under the Layer-3 clamp).
TEMP_GAIN_K = 3500.0   # per unit (B-R) normalized imbalance
TINT_GAIN = 120.0      # per unit (G - (R+B)/2) normalized imbalance


@dataclass
class Layer3Result:
    temp_delta: float = 0.0
    tint_delta: float = 0.0
    method: str = "none"          # "skin" | "gray_world" | "none"
    skin_fraction: float = 0.0
    before: dict = field(default_factory=dict)   # measured chroma before
    after: dict = field(default_factory=dict)    # expected chroma after
    def as_debug(self) -> dict:
        return {
            "layer3_method": self.method,
            "layer3_temp_delta": round(self.temp_delta, 2),
            "layer3_tint_delta": round(self.tint_delta, 3),
            "layer3_skin_fraction": round(self.skin_fraction, 4),
            "layer3_before": self.before,
            "layer3_after": self.after,
        }


def _load_rgb(path: str, size: int = 256) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    except Exception:
        return None


def _skin_mask_bisenet(path: str) -> Optional[np.ndarray]:
    sess = model_zoo.load_onnx("bisenet_parse")
    if sess is None:
        return None
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: chw})[0]
        parse = out[0].argmax(axis=0)            # class map
        skin = np.isin(parse, [1, 10]).astype(np.float32)  # skin, nose classes
        # resize mask to 256
        m = Image.fromarray((skin * 255).astype(np.uint8)).resize((256, 256))
        return (np.asarray(m, dtype=np.float32) / 255.0) > 0.5
    except Exception as e:
        log.debug("BiSeNet parse failed, heuristic skin mask: %s", e)
        return None


# --- Bounded skin-neutralization ------------------------------------------------
# A SAFETY NET, not a per-photo corrector. Measured against the photographer's own
# edits it does NOT improve accuracy (skin cast disagrees with a stylistic grade), so
# it is opt-in. Its job is only to catch a face that is clearly BLUE or clearly ORANGE
# at as-shot and nudge it back toward natural — bounded so it can never overshoot into
# a cast of its own.
#
# Natural skin, at correct WB, keeps R > G > B with a moderate warmth. The blue/orange
# balance is read as B/R; the green/magenta as G vs the mean of R and B. Both have a
# DEADZONE (skin is allowed to be naturally warm) and a hard CAP.
SKIN_BR_LOW = 0.45          # below this, skin is going orange -> cool it
SKIN_BR_HIGH = 0.62         # above this, skin is going blue -> warm it
SKIN_BR_DEAD = 0.06         # ignore small departures
SKIN_GREEN_DEAD = 0.05      # ignore small green
SKIN_TEMP_GAIN = 4000.0
SKIN_TINT_GAIN = 250.0
SKIN_MAX_TEMP = 200.0       # hard cap — refine, never rescue
SKIN_MAX_TINT = 5.0


def _srgb_to_linear(px: np.ndarray) -> np.ndarray:
    return np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)


def skin_neutralize(rgb: np.ndarray, mask: np.ndarray) -> tuple:
    """Bounded (temp_delta, tint_delta) to pull clearly-cast skin back to natural.

    Works in LINEAR light (chroma ratios are only meaningful there), on MIDTONE skin
    only (specular highlights read as white and would fake a neutral reading; shadows
    are too noisy), using the MEDIAN so a bright cheek or a stray pixel can't drag it.
    """
    px = rgb[mask]
    if px.shape[0] < 50:
        return 0.0, 0.0
    lin = _srgb_to_linear(px)
    luma = 0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]
    keep = (luma > 0.05) & (luma < 0.6) & (lin.max(axis=1) < 0.95)
    if int(keep.sum()) < 50:
        return 0.0, 0.0

    m = np.median(lin[keep], axis=0)
    s = float(m.sum()) + 1e-6
    r, g, b = (m / s)

    br = b / (r + 1e-6)
    if br > SKIN_BR_HIGH + SKIN_BR_DEAD:            # too blue -> warm
        temp = (br - SKIN_BR_HIGH) * SKIN_TEMP_GAIN
    elif br < SKIN_BR_LOW - SKIN_BR_DEAD:           # too orange -> cool
        temp = -(SKIN_BR_LOW - br) * SKIN_TEMP_GAIN
    else:
        temp = 0.0

    green = g - (r + b) / 2.0
    tint = (green - 0.02) * SKIN_TINT_GAIN if green > SKIN_GREEN_DEAD else 0.0

    return (float(np.clip(temp, -SKIN_MAX_TEMP, SKIN_MAX_TEMP)),
            float(np.clip(tint, -SKIN_MAX_TINT, SKIN_MAX_TINT)))


def skin_correction(preview_path: Optional[str]) -> tuple:
    """(temp_delta, tint_delta, skin_fraction) — bounded skin neutralization, or zeros."""
    if not preview_path or not Path(preview_path).exists():
        return 0.0, 0.0, 0.0
    rgb = _load_rgb(preview_path)
    if rgb is None:
        return 0.0, 0.0, 0.0
    mask = _skin_mask_bisenet(preview_path)
    if mask is None:
        mask = _skin_mask_heuristic(rgb)
    frac = float(mask.mean())
    if frac < 0.01:
        return 0.0, 0.0, frac
    t, i = skin_neutralize(rgb, mask)
    return t, i, frac


def _skin_mask_heuristic(rgb: np.ndarray) -> np.ndarray:
    """YCbCr-range skin detection (fallback)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    mask = (cr > 0.52) & (cr < 0.62) & (cb > 0.42) & (cb < 0.52) & (y > 0.2) & (y < 0.95)
    return mask


def _chroma(mean_rgb: np.ndarray) -> np.ndarray:
    s = mean_rgb.sum() + 1e-6
    return mean_rgb / s


def _delta_from_imbalance(mean_rgb: np.ndarray, target: np.ndarray) -> tuple:
    """Convert a chroma offset (measured vs target) into (temp_delta, tint_delta).

    Positive temp delta => warmer (fixes a blue cast). Negative => cooler.
    """
    c = _chroma(mean_rgb)
    # (B - R): if measured is bluer than target, we need to warm up (+temp).
    br_imbalance = (c[2] - target[2]) - (c[0] - target[0])
    temp_delta = TEMP_GAIN_K * br_imbalance
    # green-magenta: if measured greener than target, add magenta tint (+tint).
    g_imbalance = (c[1] - target[1]) - 0.5 * ((c[0] - target[0]) + (c[2] - target[2]))
    tint_delta = TINT_GAIN * g_imbalance
    return float(temp_delta), float(tint_delta)


def refine(preview_path: Optional[str], has_face: bool) -> Layer3Result:
    """Measure a Layer-3 WB correction from the preview. Never mutates inputs."""
    if not preview_path or not Path(preview_path).exists():
        return Layer3Result()
    rgb = _load_rgb(preview_path)
    if rgb is None:
        return Layer3Result()

    # --- skin path ---
    mask = _skin_mask_bisenet(preview_path)
    if mask is None:
        mask = _skin_mask_heuristic(rgb)
    skin_frac = float(mask.mean())

    if has_face and skin_frac > 0.01:
        skin_pixels = rgb[mask]
        mean_rgb = skin_pixels.mean(axis=0)
        temp_d, tint_d = _delta_from_imbalance(mean_rgb, SKIN_LOCUS)
        before = {"r": round(float(mean_rgb[0]), 4), "g": round(float(mean_rgb[1]), 4),
                  "b": round(float(mean_rgb[2]), 4)}
        return Layer3Result(temp_d, tint_d, "skin", skin_frac, before,
                            {"target_locus": SKIN_LOCUS.round(4).tolist()})

    # --- gray-world fallback ---
    mean_rgb = rgb.reshape(-1, 3).mean(axis=0)
    gray_target = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
    temp_d, tint_d = _delta_from_imbalance(mean_rgb, gray_target)
    before = {"r": round(float(mean_rgb[0]), 4), "g": round(float(mean_rgb[1]), 4),
              "b": round(float(mean_rgb[2]), 4)}
    return Layer3Result(temp_d, tint_d, "gray_world", skin_frac, before,
                        {"target": "neutral_gray"})

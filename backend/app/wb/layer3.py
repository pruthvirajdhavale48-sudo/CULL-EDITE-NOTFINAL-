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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .. import model_zoo
from .scene_classifier import classify_scene

log = logging.getLogger("cullandedit.layer3")

# Target skin locus for "sweet creamy warm" look — shifted warmer/more magenta than neutral.
# Neutral: [0.375, 0.33, 0.295]. Creamy warm: more red, less blue, slight magenta bias.
SKIN_LOCUS = np.array([0.395, 0.315, 0.290], dtype=np.float32)

# Gains converting a chroma imbalance into slider units.
TEMP_GAIN_K = 3500.0   # per unit (B-R) normalized imbalance
TINT_GAIN = 140.0      # slightly higher for creamy magenta tint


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


# MEASURED BUG (real job, 12-frame sample of actual faced photos): BiSeNet returns a
# valid, non-None, ALL-ZERO mask — not a failure — on a face that is small relative to
# the frame (group/wide shots, the majority of a wedding shoot: 4 real detected faces at
# ~0.5% area each, BiSeNet mask.mean() == 0.0 exactly). `if mask is None: use heuristic`
# never catches this, because None is not what BiSeNet returned — so a real, populated
# frame silently fell through to gray-world (whole-frame average, no skin protection at
# all) on most group/wide/reception shots. The YCbCr heuristic on the SAME frame found a
# real, plausible skin region. This constant is the floor below which BiSeNet's mask is
# treated the same as a failure (try the heuristic as a second opinion), not evidence the
# frame has no visible skin.
_BISENET_MIN_USABLE_FRAC = 0.01


_skin_masks = ContextVar("edit_skin_masks", default=None)


@contextmanager
def cached_skin_masks():
    """Reuse identical segmentation within one edit, with bounded memory and no stale runs."""
    token = _skin_masks.set({})
    try:
        yield
    finally:
        _skin_masks.reset(token)


def _skin_mask_bisenet(path: str) -> Optional[np.ndarray]:
    cache = _skin_masks.get()
    if cache is None:
        return _compute_skin_mask_bisenet(path)
    try:
        stat = Path(path).stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return _compute_skin_mask_bisenet(path)
    if key not in cache:
        mask = _compute_skin_mask_bisenet(path)
        if mask is None:
            return None
        if len(cache) >= 256:
            cache.pop(next(iter(cache)))
        cache[key] = mask
    return cache[key]


def _compute_skin_mask_bisenet(path: str) -> Optional[np.ndarray]:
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
# Target: "sweet creamy warm" — allow warmer skin, don't over-cool.
# Shifted deadzone to permit more warmth (creamy), slightly magenta bias for tint.
SKIN_BR_LOW = 0.38          # wider warm allowance — don't cool creamy skin
SKIN_BR_HIGH = 0.65         # blue limit
SKIN_BR_DEAD = 0.10         # wider deadzone — tolerate more natural warmth
SKIN_GREEN_DEAD = 0.05      # slightly tighter on green
SKIN_TEMP_GAIN = 5000.0     # stronger warming for blue skin
SKIN_TINT_GAIN = 350.0      # stronger magenta correction for creamy look
SKIN_MAX_TEMP = 400.0       # higher cap for strong warming
SKIN_MAX_TINT = 12.0        # allow more magenta for creamy film look


# --- Scene-aware fallback (when no skin detected) -------------------------------
# Outdoor: slight warm preference (faces often backlit, skin in shadow)
# Indoor: trust as-shot (don't force neutral gray)
SCENE_WARMTH_BIAS = {
    "daylight_direct": 80.0,      # +80K for outdoor backlit faces
    "daylight_overcast": 60.0,
    "open_shade": 100.0,          # shade often reads cool
    "golden_hour": 0.0,           # already warm
    "flash_dominant": 50.0,
    "tungsten_indoor": 0.0,       # trust as-shot for indoor
    "window_indoor": 0.0,
    "fluorescent": 0.0,
    "cool_led_venue": 0.0,
    "string_fairy_lights": 0.0,
    "candle_diya": 0.0,
    "sodium_vapor_night": 0.0,
    "mixed_window_tungsten": 0.0,
    "warm_led_banquet": 0.0,
    "stage_colored": 0.0,
}
DEFAULT_SCENE_BIAS = 30.0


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
    mask, frac = _best_skin_mask(preview_path, rgb)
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


def _best_skin_mask(preview_path: str, rgb: np.ndarray) -> tuple:
    """(mask, skin_fraction) — BiSeNet when it finds a USABLE amount of skin, otherwise
    the YCbCr heuristic. See `_BISENET_MIN_USABLE_FRAC`'s comment for the real bug this
    fixes: BiSeNet returning a valid-but-empty mask (not None) on a small-in-frame face
    used to be trusted as "no skin here", when the heuristic on the same frame found a
    real one. Never silently returns nothing: the heuristic is itself the function's own
    long-standing fallback for a no-BiSeNet frame, so trying it here carries no new risk.
    """
    bmask = _skin_mask_bisenet(preview_path)
    if bmask is not None:
        bfrac = float(bmask.mean())
        if bfrac >= _BISENET_MIN_USABLE_FRAC:
            return bmask, bfrac
    hmask = _skin_mask_heuristic(rgb)
    return hmask, float(hmask.mean())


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


def refine(preview_path: Optional[str], has_face: bool, exif: dict = None) -> Layer3Result:
    """Measure a Layer-3 WB correction from the preview. Never mutates inputs.

    Strategy:
    1. ALWAYS try skin detection first (BiSeNet if available, heuristic fallback)
       - If skin found (>1% of frame), use skin_neutralize for creamy warm correction
    2. If NO skin detected, classify scene from EXIF and apply scene-appropriate bias
       - Outdoor: slight warm bias (faces often backlit/shadowed)
       - Indoor: trust as-shot (don't force neutral)
    3. Only use gray-world as absolute last resort (unknown scene, no skin)
    """
    if not preview_path or not Path(preview_path).exists():
        return Layer3Result()
    rgb = _load_rgb(preview_path)
    if rgb is None:
        return Layer3Result()

    # --- 1. ALWAYS try skin detection first (BiSeNet + heuristic fallback) ---
    mask, skin_frac = _best_skin_mask(preview_path, rgb)

    if skin_frac > 0.01:
        # Skin detected: use bounded skin neutralization toward creamy warm locus
        skin_pixels = rgb[mask]
        mean_rgb = skin_pixels.mean(axis=0)
        temp_d, tint_d = skin_neutralize(rgb, mask)  # Uses SKIN_LOCUS + deadzones
        before = {"r": round(float(mean_rgb[0]), 4), "g": round(float(mean_rgb[1]), 4),
                  "b": round(float(mean_rgb[2]), 4)}
        return Layer3Result(temp_d, tint_d, "skin", skin_frac, before,
                            {"target_locus": SKIN_LOCUS.round(4).tolist()})

    # --- 2. NO SKIN: Classify scene from EXIF, apply scene-appropriate bias ---
    scene_key = "unknown"
    scene_conf = 0.0
    if exif:
        scene_key, scene_conf = classify_scene(exif)

    # Get scene-appropriate warmth bias
    bias_k = SCENE_WARMTH_BIAS.get(scene_key, DEFAULT_SCENE_BIAS)
    bias_k = bias_k * scene_conf  # Scale by confidence

    # Compute gray-world delta for tint only (temp handled by scene bias)
    mean_rgb = rgb.reshape(-1, 3).mean(axis=0)
    gray_target = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
    _, tint_d = _delta_from_imbalance(mean_rgb, gray_target)

    # Temp delta = scene bias (positive = warm up)
    temp_d = bias_k

    # For indoor scenes, also check if as-shot is extremely cool/blue
    # If so, add a small warming correction even indoors
    if bias_k == 0 and exif:
        as_shot = exif.get("as_shot_temp_k", 0)
        if as_shot and as_shot < 4000:  # Very cool as-shot
            temp_d = 100.0  # Slight warm correction

    # FALLBACK: If scene classification failed (unknown/low confidence),
    # fall back to gray-world for temperature as well
    if scene_key == "unknown" or scene_conf < 0.3:
        temp_d, _ = _delta_from_imbalance(mean_rgb, gray_target)
        method = "gray_world"
    else:
        method = f"scene_{scene_key}"

    before = {"r": round(float(mean_rgb[0]), 4), "g": round(float(mean_rgb[1]), 4),
              "b": round(float(mean_rgb[2]), 4)}
    return Layer3Result(temp_d, tint_d, method, skin_frac, before,
                        {"scene": scene_key, "confidence": round(scene_conf, 2),
                         "bias_applied_k": round(bias_k, 1)})

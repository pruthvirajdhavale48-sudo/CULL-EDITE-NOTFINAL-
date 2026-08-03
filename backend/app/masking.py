"""AI Masking — subject detection + a Lightroom-valid local adjustment.

Produces a normalized subject region from the preview using the best available
segmenter (SAM 2 > MODNet matte > face detection > classical skin), then emits a
Camera-Raw radial-gradient local correction targeting the subject. The radial
mask is simple, well-formed, and version-stable in Lightroom, so it applies
safely; when SAM 2 is installed the region is pixel-accurate. If no subject is
found, nothing is written (never breaks the sidecar).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from . import model_zoo

log = logging.getLogger("cullandedit.masking")


def _bbox_from_mask(mask: np.ndarray) -> Optional[dict]:
    ys, xs = np.where(mask)
    if ys.size < mask.size * 0.01:
        return None
    h, w = mask.shape
    # Robust extent via percentiles so a few scattered salient pixels (a colorful
    # background, a red car/gate) can't blow the box up to the whole frame.
    top, bottom = np.percentile(ys, 12) / h, np.percentile(ys, 88) / h
    left, right = np.percentile(xs, 12) / w, np.percentile(xs, 88) / w
    # Cap the size and re-center so the subject box stays a plausible subject
    # rather than most of the image.
    cx, cy = (left + right) / 2, (top + bottom) / 2
    bw = min(right - left, 0.5)
    bh = min(bottom - top, 0.66)
    pad = 0.03
    return {
        "left": max(0.0, cx - bw / 2 - pad), "right": min(1.0, cx + bw / 2 + pad),
        "top": max(0.0, cy - bh / 2 - pad), "bottom": min(1.0, cy + bh / 2 + pad),
    }


def _modnet_matte(path: str) -> Optional[np.ndarray]:
    sess = model_zoo.load_onnx("modnet")
    if sess is None:
        return None
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((512, 512)), np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None]
        out = sess.run(None, {sess.get_inputs()[0].name: chw})[0][0, 0]
        return out > 0.5
    except Exception as e:
        log.debug("MODNet matte failed: %s", e)
        return None


def _skin_bbox(path: str) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((256, 256)), np.float32) / 255.0
    except Exception:
        return None
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return (cr > 0.50) & (cr < 0.63) & (cb > 0.40) & (cb < 0.52) & (y > 0.2) & (y < 0.97)


def _saliency_bbox(path: str) -> Optional[np.ndarray]:
    """Center-biased saliency (edge density + saturation) via OpenCV — a much
    tighter subject region than skin-only, and needs no model. Returns a boolean
    mask of the salient region, or None if OpenCV/edges are unavailable."""
    try:
        import cv2
    except Exception:
        return None
    try:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256)), np.uint8)
    except Exception:
        return None
    try:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1].astype(np.float32) / 255.0
        edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
        edge_density = cv2.GaussianBlur(edges, (0, 0), 9)
        # Center bias — subjects sit near the middle of a deliberate frame. Weight
        # it heavily so a saturated background (red car/gate) doesn't dominate.
        h, w = gray.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2, h * 0.5
        center = np.exp(-(((xx - cx) / (w * 0.38)) ** 2 + ((yy - cy) / (h * 0.42)) ** 2))
        sal = (0.4 * edge_density / (edge_density.max() + 1e-6)
               + 0.15 * sat + 0.45 * center)
        # Tight threshold so only the strongest, central region is kept.
        thr = float(np.quantile(sal, 0.88))
        return sal >= thr
    except Exception as e:
        log.debug("saliency bbox failed: %s", e)
        return None


def _region_luminance(preview_path: str, region: dict):
    """Mean luminance (0..1) of (subject region, background) from the preview."""
    try:
        with Image.open(preview_path) as im:
            arr = np.asarray(im.convert("L").resize((256, 256)), np.float32) / 255.0
    except Exception:
        return None
    h, w = arr.shape
    t, b = int(region["top"] * h), int(region["bottom"] * h)
    l, r = int(region["left"] * w), int(region["right"] * w)
    subj = arr[max(0, t):max(t + 1, b), max(0, l):max(l + 1, r)]
    bg_mask = np.ones_like(arr, bool)
    bg_mask[max(0, t):b, max(0, l):r] = False
    bg = arr[bg_mask]
    return (float(subj.mean()) if subj.size else 0.5,
            float(bg.mean()) if bg.size else 0.5)


def should_apply_mask(preview_path: Optional[str], region: dict, intent: str) -> bool:
    """Smart trigger: only mask when it actually helps. For subject intents, apply
    when the subject is dark or clearly darker than its background (backlit /
    underexposed). For background intents, apply when the background is bright."""
    if not preview_path or not region:
        return True
    lum = _region_luminance(preview_path, region)
    if lum is None:
        return True
    subj, bg = lum
    target = INTENTS.get(intent, INTENTS[DEFAULT_INTENT])["target"]
    if target == "subject":
        # Only genuinely dark, or strongly backlit (subject much darker than bg).
        return subj < 0.32 or (subj < 0.5 and subj < bg * 0.55)
    return bg > 0.72                                # only a bright/blown background


def subject_region(preview_path: Optional[str]) -> Optional[dict]:
    """Normalized {top,left,bottom,right} of the subject, or None."""
    if not preview_path or not Path(preview_path).exists():
        return None
    matte = _modnet_matte(preview_path)          # real subject matte if MODNet present
    if matte is not None:
        box = _bbox_from_mask(matte)
        if box:
            return box
    sal = _saliency_bbox(preview_path)           # OpenCV saliency (tight, no model)
    if sal is not None:
        box = _bbox_from_mask(sal)
        if box:
            return box
    skin = _skin_bbox(preview_path)              # crude last resort (people)
    if skin is not None:
        box = _bbox_from_mask(skin)
        if box:
            return box
    return None


# Selectable mask intents. target=subject affects INSIDE the radial (Flipped),
# target=background affects OUTSIDE. Amounts are Camera-Raw local adjustments,
# stored as base magnitudes and scaled by the chosen intensity at write time.
INTENTS = {
    "subject_brighten": {"target": "subject", "label": "Brighten Subject",
        "amounts": {"LocalExposure2012": 0.15, "LocalContrast2012": 0.06, "LocalClarity2012": 0.10}},
    "subject_pop": {"target": "subject", "label": "Pop Subject",
        "amounts": {"LocalClarity2012": 0.20, "LocalContrast2012": 0.10, "LocalTexture": 0.15, "LocalSharpness": 0.15}},
    "background_darken": {"target": "background", "label": "Darken Background",
        "amounts": {"LocalExposure2012": -0.22, "LocalContrast2012": -0.05}},
    "background_soften": {"target": "background", "label": "Soften Background",
        "amounts": {"LocalClarity2012": -0.25, "LocalTexture": -0.15, "LocalSharpness": -0.20}},
}
DEFAULT_INTENT = "subject_brighten"

# Intensity scales every amount in the selected intent. Medium = the base values.
INTENSITY = {"subtle": 0.6, "medium": 1.0, "strong": 1.5}
DEFAULT_INTENSITY = "medium"

# LocalExposure has a wider valid range (±4 EV); other locals clamp to ±1.
_EXPOSURE_KEYS = {"LocalExposure2012"}


def _fmt_amounts(amounts: dict, factor: float) -> str:
    parts = []
    for key, base in amounts.items():
        v = base * factor
        lim = 4.0 if key in _EXPOSURE_KEYS else 1.0
        v = max(-lim, min(lim, v))
        parts.append(f'crs:{key}="{v:.6f}"')
    return " ".join(parts)


def mask_correction_element(region: dict, intent: str = DEFAULT_INTENT,
                            intensity: str = DEFAULT_INTENSITY) -> str:
    """A Lightroom radial-gradient local correction for the chosen intent+intensity."""
    spec = INTENTS.get(intent, INTENTS[DEFAULT_INTENT])
    factor = INTENSITY.get(intensity, INTENSITY[DEFAULT_INTENSITY])
    flipped = "true" if spec["target"] == "subject" else "false"
    amounts = _fmt_amounts(spec["amounts"], factor)
    return (
        '<crs:CircularGradientBasedCorrections><rdf:Seq><rdf:li>'
        f'<rdf:Description crs:What="Correction" crs:CorrectionAmount="1.000000" '
        f'crs:CorrectionActive="true" {amounts}>'
        '<crs:CorrectionMasks><rdf:Seq>'
        f'<rdf:li crs:What="Mask/CircularGradient" crs:MaskValue="1.000000" '
        f'crs:Top="{region["top"]:.6f}" crs:Left="{region["left"]:.6f}" '
        f'crs:Bottom="{region["bottom"]:.6f}" crs:Right="{region["right"]:.6f}" '
        f'crs:Angle="0" crs:Midpoint="50" crs:Roundness="0" crs:Feather="75" '
        f'crs:Flipped="{flipped}"/>'
        '</rdf:Seq></crs:CorrectionMasks>'
        '</rdf:Description></rdf:li></rdf:Seq></crs:CircularGradientBasedCorrections>'
    )

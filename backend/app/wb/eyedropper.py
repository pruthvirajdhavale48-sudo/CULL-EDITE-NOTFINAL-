"""Automatic Lightroom eyedropper — find a neutral object, measure it off the SENSOR.

This sits IN FRONT of the existing WB stack. It does not replace anything: when it finds
a trustworthy neutral it supplies the anchor, and the existing resolver / style model /
layer3 carry on as the refinement stage exactly as before. When it doesn't, it returns
None and nothing changes.

WHY IT EXISTS — measured, on the photographer's own catalog. A Canon R5 and R6 shooting
the same couple, minutes apart, wrote 5632 K vs 4353 K: a 1279 K split down the middle of
one set of portraits. Their as-shot metadata differs by 822 K and their own AWB readings by
807 K. Two Canon bodies pointed at the same light do not really disagree by 800 K — LibRaw
exposes only the D65 colour matrix, so each BODY carries its own conversion bias (the same
root cause as `kelvin.tint_bias`). Every previous fix averaged the two wrong numbers.
A neutral object doesn't care which body photographed it.

THE TWO TRAPS, both hit and measured before this file existed:

  1. NEVER measure the white on the embedded JPEG. It is rendered with the camera's own
     white balance, so a camera renders its own white AS WHITE by definition. Measured:
     both bodies' preview-whites agreed to 1% (R/G 0.9945 vs 1.0024) while their metadata
     differed by 822 K — the preview only reveals a body's residual against its own
     assumption. Correcting from it made the gap WORSE (822 -> 995 K).

  2. "The brightest unclipped region" is the SKY, not the dress. Outdoors the sky is
     brighter than anything else, and it is a 7000 K+ light SOURCE, not a neutral object
     lit by it. Measured: sampling the brightest raw region read 7186 K on the R5 (camera
     said 5833 K) and widened the body gap to 1304 K. Lightroom's eyedropper works because
     a HUMAN clicks the dress.

So the split here is deliberate: IDENTIFY the neutral on the preview (where the camera's
WB has already made colours roughly right, so sky reads blue, grass green and skin skin —
none of which is knowable in unbalanced raw), then MEASURE it on the sensor (where the
illuminant is still intact). Identify in corrected space, measure in raw space.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

log = logging.getLogger("cullandedit.wb.eyedropper")

# --- what counts as a neutral OBJECT (judged on the WB-corrected preview) --------
# Saturation ceiling. Above this the object has a colour of its own — a blue sky, grass,
# a red lehenga — and its raw values describe its pigment, not the light.
MAX_SAT = float(os.environ.get("CULLEDIT_EYE_MAX_SAT", "0.10"))
# Below this the object is too dark to carry a clean chroma: noise dominates and the
# black level swamps the signal.
MIN_LUM = float(os.environ.get("CULLEDIT_EYE_MIN_LUM", "0.18"))
# Clipped pixels have NO colour left — a blown highlight is (1,1,1) whatever the light.
MAX_LUM = float(os.environ.get("CULLEDIT_EYE_MAX_LUM", "0.92"))
# The sky is the classic false neutral: bright, huge, often near-white when overcast, and
# a light SOURCE rather than a lit object. Nothing in the top of the frame is trusted
# unless it is part of a detected subject.
SKY_TOP_FRAC = float(os.environ.get("CULLEDIT_EYE_SKY_TOP", "0.30"))
# Fewest preview pixels a candidate needs. Below this a stray specular or a JPEG artefact
# can win, and its raw average is noise.
MIN_PATCH_PX = int(os.environ.get("CULLEDIT_EYE_MIN_PX", "400"))
# Confidence below which we do not claim to have found a neutral and defer to the existing
# AI — exactly the spec's "only fall back when no reliable neutral exists".
MIN_CONFIDENCE = float(os.environ.get("CULLEDIT_EYE_MIN_CONF", "0.45"))


@dataclass
class Eyedrop:
    temp: float
    tint: float
    confidence: float          # 0..1
    source: str                # "subject" | "scene" — what the neutral was found on
    px: int                    # preview pixels in the patch
    raw_rgb: Tuple[float, float, float]   # the measured sensor neutral, normalised on G


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Rough YCbCr skin. Skin is a strong false neutral: it is low-saturation, bright, and
    everywhere at a wedding — and it is emphatically not grey."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return (cb > 0.32) & (cb < 0.50) & (cr > 0.52) & (cr < 0.68) & (y > 0.15)


def find_patch(preview_path: str, subject=None) -> Optional[dict]:
    """Locate a neutral OBJECT on the preview. Returns a normalised bbox + a mask.

    Identification happens here, on the camera-balanced preview, because that is the only
    place colour means anything: in unbalanced raw everything carries the illuminant and
    "blue sky" is not a distinguishable idea.
    """
    try:
        from PIL import Image
        with Image.open(preview_path) as im:
            im.thumbnail((512, 512))
            rgb = np.asarray(im.convert("RGB"), np.float32) / 255.0
    except Exception as e:
        log.debug("eyedropper: cannot read %s: %s", preview_path, e)
        return None
    if rgb.ndim != 3:
        return None

    H, W = rgb.shape[:2]
    lin = _srgb_to_linear(rgb)
    mx, mn = lin.max(2), lin.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)

    ok = (sat < MAX_SAT) & (lum > MIN_LUM) & (mx < MAX_LUM) & (~_skin_mask(lin))

    # Everything above SKY_TOP_FRAC is refused by default — see the module docstring; the
    # sky is the false neutral that broke the first attempt.
    sky = np.zeros_like(ok)
    sky[: int(H * SKY_TOP_FRAC), :] = True

    best = None
    # A neutral ON THE SUBJECT (the dress, a white shirt) is worth far more than one
    # anywhere else: it is lit by the same light as the face the photographer cares about,
    # and it cannot be the sky.
    if subject is not None:
        x0, y0, x1, y1 = [int(v) for v in (subject[0] * W, subject[1] * H,
                                           subject[2] * W, subject[3] * H)]
        sub = np.zeros_like(ok)
        sub[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
        m = ok & sub
        if m.sum() >= MIN_PATCH_PX:
            best = ("subject", m)

    if best is None:
        m = ok & (~sky)
        if m.sum() >= MIN_PATCH_PX:
            best = ("scene", m)

    if best is None:
        return None

    source, m = best
    # Of the neutral pixels, take the BRIGHTEST — the whitest object present, which is what
    # a photographer clicks. Bounded above by MAX_LUM so it is never a clipped highlight.
    thr = np.percentile(lum[m], 75)
    m = m & (lum >= thr)
    if m.sum() < MIN_PATCH_PX // 4:
        return None

    ys, xs = np.nonzero(m)
    return {
        "source": source,
        "px": int(m.sum()),
        # normalised bbox, so the caller can map it onto the sensor at any resolution
        "box": (xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H),
        "sat": float(sat[m].mean()),
        "lum": float(lum[m].mean()),
        "spread": float(lum[m].std()),
    }


def measure_raw(raw_path: str, box) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(neutral_rgb, xyz_to_cam) — the sensor's response inside `box`, no WB applied.

    Reads the Bayer mosaic directly and averages each channel over the region. No
    demosaic: interpolating pixels we are about to average would only cost time. Measured
    1.11 s on a 45 MP CR3 vs 1.5 s for a full postprocess, and it is dominated by reading
    the file, not by compute.
    """
    try:
        import rawpy
    except ImportError:
        return None
    try:
        with rawpy.imread(str(raw_path)) as raw:
            bayer = raw.raw_image_visible
            colors = raw.raw_colors_visible
            black = np.asarray(raw.black_level_per_channel, np.float32)
            white = float(raw.white_level)
            mat = np.asarray(raw.rgb_xyz_matrix, np.float64)[:3, :3]

            h, w = bayer.shape[:2]
            x0, y0, x1, y1 = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, max(x1, x0 + 8)), min(h, max(y1, y0 + 8))
            bb = bayer[y0:y1, x0:x1].astype(np.float32)
            cc = colors[y0:y1, x0:x1]

            out = []
            for ci in (0, 1, 2):                      # R, G, B  (3 = second green)
                sel = (cc == ci) if ci != 1 else ((cc == 1) | (cc == 3))
                if sel.sum() < 8:
                    return None
                # Black level is per-channel and NOT optional: on the R5 it is 2046 of a
                # 16383 range — 12% of the scale. Skipping it drags every channel toward
                # each other and flattens the measured illuminant.
                v = bb[sel] - black[min(ci, len(black) - 1)]
                v = v[(v > 0) & (v < (white - black[min(ci, len(black) - 1)]) * 0.98)]
                if v.size < 8:
                    return None
                out.append(float(v.mean()))
        n = np.asarray(out, np.float64)
        if n[1] <= 0:
            return None
        return n / n[1], mat
    except Exception as e:
        log.debug("eyedropper: raw read failed for %s: %s", raw_path, e)
        return None


def subject_box(preview_path: str) -> Optional[Tuple[float, float, float, float]]:
    """Normalised box around the PEOPLE — where the white shirt and the dress are.

    This is the difference between an eyedropper and a guess. Clicking "the brightest
    neutral thing in the frame" finds the sky; a photographer clicks the dress. The face
    tells us where the person is, and the clothing hangs BELOW it: roughly 7-8 head
    heights for a standing adult, which is the classic figure-drawing proportion and good
    enough to bound a search region (we are not segmenting the garment, only telling the
    neutral search where to look).

    Returns None when no face is found — the caller then falls back to a scene-wide
    search, which is weaker but better than nothing.
    """
    try:
        from ..culling.detectors import _analyze_faces_insight, _detect_faces_yunet
    except Exception:
        return None
    boxes = []
    try:
        ins, gray = _analyze_faces_insight(preview_path)
        if ins and gray is not None:
            H, W = gray.shape
            for f in ins:
                x1, y1, x2, y2 = [float(v) for v in f["bbox"]]
                boxes.append((x1 / W, y1 / H, x2 / W, y2 / H))
        else:
            rows, g2 = _detect_faces_yunet(preview_path)
            if rows is not None and len(rows) and g2 is not None:
                H, W = g2.shape
                for r in rows:
                    x, y, w, h = (float(v) for v in r[:4])
                    boxes.append((x / W, y / H, (x + w) / W, (y + h) / H))
    except Exception as e:
        log.debug("eyedropper: face detect failed: %s", e)
        return None
    if not boxes:
        return None

    # Union of every person's TORSO region: from the chin down, widened either side of
    # the head. Not the face itself — skin is a false neutral and is masked out anyway.
    l = min(b[0] for b in boxes)
    r = max(b[2] for b in boxes)
    top = min(b[1] for b in boxes)
    chin = max(b[3] for b in boxes)
    head_h = max((b[3] - b[1]) for b in boxes)
    head_w = max((b[2] - b[0]) for b in boxes)
    return (
        max(0.0, l - head_w * SUBJECT_SIDE_HEADS),
        min(1.0, chin),                                   # start BELOW the face
        min(1.0, r + head_w * SUBJECT_SIDE_HEADS),
        min(1.0, chin + head_h * SUBJECT_BODY_HEADS),
    )


# A standing adult is ~7.5 heads tall; from the chin down that leaves ~6.5 of body. Cut
# short of the full figure so the region stays on clothing rather than running onto the
# ground the subject is standing on.
SUBJECT_BODY_HEADS = float(os.environ.get("CULLEDIT_EYE_BODY_HEADS", "5.5"))
# Shoulders are wider than a head — reach out either side so a dress/veil is included.
SUBJECT_SIDE_HEADS = float(os.environ.get("CULLEDIT_EYE_SIDE_HEADS", "1.6"))


def _confidence(patch: dict) -> float:
    """How much we trust this neutral. Drives the spec's "fall back to the AI" rule."""
    # Neutrality is the whole claim — a patch at the saturation ceiling is barely neutral.
    neutral = 1.0 - min(patch["sat"] / MAX_SAT, 1.0)
    # More pixels = a more stable average.
    area = min(patch["px"] / 4000.0, 1.0)
    # A flat patch is one object; a busy one is several things averaged into a lie.
    flat = 1.0 - min(patch["spread"] / 0.18, 1.0)
    # A neutral on the subject is worth more than one found loose in the scene.
    bonus = 1.0 if patch["source"] == "subject" else 0.82
    return float(np.clip((0.45 * neutral + 0.30 * area + 0.25 * flat) * bonus, 0.0, 1.0))


def eyedrop(raw_path: str, preview_path: str, subject=None) -> Optional[Eyedrop]:
    """The full engine: find a neutral, measure it on the sensor, solve for Temp/Tint.

    Returns None when there is no trustworthy neutral — the caller then keeps whatever the
    existing WB stack produced. It never raises.
    """
    if not preview_path or not raw_path or not Path(raw_path).exists():
        return None
    # Find the PEOPLE first. Sampling the dress is the entire difference between this and
    # "the brightest neutral thing", which is the sky. Falls back to a scene-wide search
    # when there is nobody in frame (a detail shot, a venue).
    box = subject_box(preview_path) if subject is None else subject
    patch = find_patch(preview_path, box)
    if not patch:
        patch = find_patch(preview_path, None) if box is not None else None
    if not patch:
        return None
    conf = _confidence(patch)
    if conf < MIN_CONFIDENCE:
        log.debug("eyedropper: neutral too weak (conf %.2f) — deferring to the AI", conf)
        return None
    got = measure_raw(raw_path, patch["box"])
    if not got:
        return None
    neutral, mat = got
    from .kelvin import neutral_to_temp_tint
    tt = neutral_to_temp_tint(list(neutral), mat)
    if not tt:
        return None
    temp, tint = tt
    if not (2000.0 <= temp <= 12000.0) or abs(tint) > 60.0:
        # A neutral that solves outside plausible daylight/tungsten is not a neutral —
        # something coloured got in. Defer rather than write a wild number.
        log.debug("eyedropper: implausible solve %.0fK/%.1f — deferring", temp, tint)
        return None
    return Eyedrop(temp=float(temp), tint=float(tint), confidence=conf,
                   source=patch["source"], px=patch["px"],
                   raw_rgb=(float(neutral[0]), float(neutral[1]), float(neutral[2])))

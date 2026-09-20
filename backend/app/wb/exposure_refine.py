"""Trained-exposure refinement: re-evaluate the photo AFTER exposure and tone are both known.

Order (the Trained-edits Exposure path only; AI Exposure never comes through here):

    Preset -> image analysis -> Exposure -> Highlights/Shadows/Whites/Blacks/Contrast
           -> re-evaluate face + histogram -> small correction -> final limits

Exposure used to be decided before the tone sliders existed, so it could not see what the
preset and Basic Settings were about to do to the same pixels. Here the preview is re-rendered
(approximately) with the chosen exposure AND tone, the face and the highlights are measured on
that result, and exposure is nudged by a bounded amount (max_step_ev) in proportion to how far
the face sits from where the photographer's own finished edits put it, and how much clips.

The render is an approximation of Lightroom, not a replica. That is acceptable because the
correction is FITTED THROUGH THE SAME RENDER on the photographer's finished edits: the
approximation's systematic error appears on both sides and cancels.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np


TONE_KEYS = ("Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Contrast2012")


def _linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _encode(x):
    x = np.maximum(x, 0.0)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - .055)


def analysis_from_rgb(rgb: np.ndarray, face_boxes=()) -> dict:
    """Linear luminance of the preview (as shot) + the face region, at a small size.

    Face = the CENTRE of each detected face box (cheeks/forehead, not hair or background),
    kept only where the colour is plausibly skin. Not the BiSeNet skin mask: on a shaded
    wall of foliage and brick it labelled 69% of the frame "skin" (measured, SAJ63566).
    `face_boxes` are (x, y, w, h) as fractions of the frame.
    """
    rgb = np.asarray(rgb, np.float32)
    lum = _linear(rgb) @ np.array([.2126, .7152, .0722], np.float32)
    H, W = lum.shape
    face = np.zeros((H, W), bool)
    for (x, y, w, h) in face_boxes or ():
        x0, x1 = int((x + .25 * w) * W), int(math.ceil((x + .75 * w) * W))
        y0, y1 = int((y + .25 * h) * H), int(math.ceil((y + .80 * h) * H))
        face[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    plausible = (r > g * 1.02) & (r > b * 1.05) & (lum > .004) & (lum < .95)
    face &= plausible
    return {"lum": lum, "face": face if face.sum() >= 6 else None}


def face_boxes(preview_path: str):
    """Face boxes as frame fractions, from the app's existing YuNet detector (read-only use)."""
    try:
        import cv2
        from ..straighten.estimators.faces import _detect_yunet
        bgr = cv2.imread(preview_path)
        if bgr is None:
            return []
        H, W = bgr.shape[:2]
        k = 960.0 / max(H, W)
        if k < 1:
            bgr = cv2.resize(bgr, (int(W * k), int(H * k)))
            H, W = bgr.shape[:2]
        return [(f.box[0] / W, f.box[1] / H, f.box[2] / W, f.box[3] / H)
                for f in _detect_yunet(bgr, 0.6)]
    except Exception:                                    # noqa: BLE001
        return []


def load_analysis(preview_path: str, boxes=None) -> Optional[dict]:
    try:
        from PIL import Image
        with Image.open(preview_path) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            rgb = np.asarray(im, np.float32) / 255.0
        return analysis_from_rgb(rgb, face_boxes(preview_path) if boxes is None else boxes)
    except Exception:                                    # noqa: BLE001
        return None


def render(lum: np.ndarray, ev: float, tone: dict) -> np.ndarray:
    """Perceptual [0,1] luminance after exposure and the Basic tone sliders (approximate)."""
    v = _encode(lum * (2.0 ** ev))                       # unclipped: highlights can recover
    sh = float(tone.get("Shadows2012") or 0) / 100.0
    hi = float(tone.get("Highlights2012") or 0) / 100.0
    wh = float(tone.get("Whites2012") or 0) / 100.0
    bl = float(tone.get("Blacks2012") or 0) / 100.0
    ct = float(tone.get("Contrast2012") or 0) / 100.0
    vc = np.clip(v, 0.0, 1.2)
    m_sh = np.clip(1.0 - vc / 0.5, 0, 1) ** 2
    m_hi = np.clip((vc - 0.5) / 0.5, 0, 1) ** 2
    m_bl = np.clip(1.0 - vc / 0.25, 0, 1) ** 2
    m_wh = np.clip((vc - 0.75) / 0.25, 0, 1) ** 2
    v = v + 0.25 * sh * m_sh + 0.30 * hi * m_hi + 0.12 * bl * m_bl + 0.15 * wh * m_wh
    v = 0.5 + (v - 0.5) * (1.0 + 0.3 * ct)
    return np.clip(v, 0.0, 1.0)


def measure(an: dict, ev: float, tone: dict) -> dict:
    v = render(an["lum"], ev, tone)
    face = float(np.median(v[an["face"]])) if an.get("face") is not None else None
    h, w = v.shape
    centre = v[h//4:max(h//4+1,3*h//4), w//4:max(w//4+1,3*w//4)]
    return {"face": face, "clip": float((v >= 0.98).mean()),
            "midtone": float(np.median(centre))}


def target_path() -> Path:
    from ..training.predict import NUMPY_MODEL
    return Path(NUMPY_MODEL).with_name("slider_routing.json")


# --- the small correction ------------------------------------------------------------------
#
# Fitted on the photographer's finished edits (800 held photos from the Learner-pushed
# catalogs), rendered through `render` above. MEASURED, held-out over 20 random half splits:
# MAE 0.442 -> 0.425 EV, within +/-0.25 EV 37.6% -> 39.8%, too-dark 15.5% -> 14.7%, bias
# -0.03 -> -0.01. The signal: a face that renders BRIGHT after exposure + tone means the
# trained exposure was too high (+0.31 EV at face > 0.7), a dark one too low (-0.41 EV).
DEFAULT_PARAMS = {"face_ref": 0.4592, "clip_ref": 0.0, "w_face": -0.4196, "w_has_face": -0.2839,
                  "w_clip": -0.0694, "bias": 0.2872, "max_step_ev": 0.5}


def load_params() -> dict:
    try:
        p = json.loads(target_path().read_text()).get("exposure_refine") or {}
        if all(k in p for k in DEFAULT_PARAMS):
            return {k: float(p[k]) for k in DEFAULT_PARAMS}
    except Exception:                                    # noqa: BLE001
        pass
    return dict(DEFAULT_PARAMS)


def correction(m: dict, params: dict) -> float:
    has = m.get("face") is not None
    x_face = math.log2(max(m["face"], 1e-3) / max(params["face_ref"], 1e-3)) if has else 0.0
    x_clip = math.log2((m["clip"] + 1e-3) / (params["clip_ref"] + 1e-3))
    d = (params["w_face"] * x_face + params["w_has_face"] * float(has)
         + params["w_clip"] * x_clip + params["bias"])
    if not has:
        # Missing face evidence is not evidence of underexposure. The fitted
        # intercept used to add +0.287 EV to ordinary unclipped group photos.
        d = min(0.0, params["w_clip"] * x_clip)
        midtone = m.get("midtone", 0.0)
        if midtone > .60:
            d = min(d, -math.log2(float(_linear(np.asarray(midtone))) /
                                 float(_linear(np.asarray(.60)))))
    step = params["max_step_ev"]
    return float(max(-step, min(step, d)))


def refine_trained_exposure(preview_path: str, trained_ev: float, tone: dict,
                            limits: tuple[float, float]) -> tuple[float, dict]:
    """Re-evaluate face + histogram with the FINAL exposure and tone, nudge, then apply the
    final limits. Returns (exposure, trace). No preview -> the trained value, limited."""
    lo, hi = limits
    an = load_analysis(preview_path) if preview_path else None
    if an is None:
        return float(max(lo, min(hi, trained_ev))), {"skipped": "no preview"}
    params = load_params()
    before = measure(an, trained_ev, tone)
    d = correction(before, params)
    ev = float(max(lo, min(hi, trained_ev + d)))
    # A positive learned target must not wash out already bright midtones.
    # Evaluate AFTER tone and preserve high-key originals and dark backlit faces.
    # This guard only reduces a positive lift; it never invents a brightening.
    reference = measure(an, 0.0, tone)
    candidate = measure(an, ev, tone)
    ceiling = max(.60, reference["midtone"] + .04)
    guard_applied = False
    if ev > max(0.0, lo) and (candidate["face"] is None or candidate["face"] >= .62) \
            and candidate["midtone"] > ceiling:
        low, high = max(0.0, lo), ev
        for _ in range(12):
            mid = (low + high) / 2
            if measure(an, mid, tone)["midtone"] > ceiling:
                high = mid
            else:
                low = mid
        ev = low
        guard_applied = True
    after = measure(an, ev, tone)
    # A flash-lit face can be washed out while central midtones remain dark.
    # Protect the measured subject independently of the background, allowing
    # naturally bright originals and never adding a lift in this guard.
    face_guard = False
    if candidate["face"] is not None and reference["face"] is not None:
        face_ceiling = max(.62, reference["face"] + .04)
        if ev > max(0.0, lo) and after["face"] > face_ceiling:
            low, high = max(0.0, lo), ev
            for _ in range(12):
                mid = (low + high) / 2
                if measure(an, mid, tone)["face"] > face_ceiling:
                    high = mid
                else:
                    low = mid
            ev = low
            face_guard = True
            after = measure(an, ev, tone)
    return ev, {"trained_ev": round(trained_ev, 3), "nudge_ev": round(d, 3), "final_ev": round(ev, 3),
                "face_before": None if before["face"] is None else round(before["face"], 3),
                "face_after": None if after["face"] is None else round(after["face"], 3),
                "clip_before": round(before["clip"], 4), "clip_after": round(after["clip"], 4),
                "midtone_before": round(before["midtone"], 4),
                "midtone_after": round(after["midtone"], 4),
                "bright_midtone_guard": guard_applied,
                "bright_face_guard": face_guard}

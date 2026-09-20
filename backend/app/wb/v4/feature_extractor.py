"""Modular feature extraction for the V4 white-balance model (Task 2).

The extractor turns one decoded preview (RGB uint8) plus its camera metadata into a named
float vector. It is built from independent GROUPS (Task 6) — metadata, histograms,
illuminant estimators, faces, neutral regions, scene brightness — each of which can be
switched off in `FeatureConfig.groups` without disturbing the others. A disabled group
contributes ZERO columns (it is not zero-filled), so the vector width is exactly the sum of
the enabled groups.

Every group returns `(values, names)` in lock-step, so the assembled vector always has a
human-readable name per column. That naming is what makes Task 5 (feature importance)
answerable years from now: "which column is #212" has an answer.

The extractor is deliberately free of any model loading. Face detection happens one level
up (the dataset builder owns the shared YuNet session) and boxes are passed in, so this
module stays pure and unit-testable on a plain numpy array.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ...training.camera import (CameraMetadata, CameraRegistry, LensRegistry,
                                camera_features, lens_features, scalar_features)
from .config import FeatureConfig

Box = Tuple[int, int, int, int]          # x, y, w, h
NamedVec = Tuple[np.ndarray, List[str]]


# --------------------------------------------------------------------------------------- #
# Small helpers shared by several groups.
# --------------------------------------------------------------------------------------- #
def _as_float01(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 (or float) -> float32 in [0,1]."""
    a = np.asarray(rgb)
    if a.dtype != np.float32 and a.dtype != np.float64:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32)
        if a.max() > 1.5:
            a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _luminance(rgb01: np.ndarray) -> np.ndarray:
    return 0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]


def _chroma(illum: Sequence[float]) -> Tuple[float, float]:
    """An illuminant RGB estimate -> 2 chromaticity coords (r, b) that are exposure-free.
    This is the representation that actually carries colour-cast signal; the raw magnitude
    (how bright the estimate is) is exposure, which the WB target is defined to ignore."""
    r, g, b = (float(illum[0]), float(illum[1]), float(illum[2]))
    s = r + g + b + 1e-6
    return r / s, b / s


# --------------------------------------------------------------------------------------- #
# GROUP: metadata (camera one-hot + optional lens one-hot + shooting scalars).
# Reuses the exact V2 registries so a camera means the same slot it does in the shipping
# model, and so V4 inherits the measured decisions baked into camera.py.
# --------------------------------------------------------------------------------------- #
def metadata_features(meta: Optional[CameraMetadata],
                      cam_reg: Optional[CameraRegistry],
                      lens_reg: Optional[LensRegistry],
                      include_lens: bool) -> NamedVec:
    cam = camera_features(meta, cam_reg)
    inv_c = {v: k for k, v in (cam_reg.slots.items() if cam_reg else {})}
    names = [f"cam_{inv_c.get(i, 'unseen')}" for i in range(cam.shape[0])]
    parts = [cam]
    if include_lens:
        lens = lens_features(meta, lens_reg)
        inv_l = {v: k for k, v in (lens_reg.slots.items() if lens_reg else {})}
        names += [f"lens_{inv_l.get(i, 'unseen')}" for i in range(lens.shape[0])]
        parts.append(lens)
    scal = scalar_features(meta)                       # iso, aperture, focal, shutter (log-scaled)
    names += ["meta_iso", "meta_aperture", "meta_focal", "meta_shutter"]
    parts.append(scal)
    # Extra scalars the spec asks for; present when EXIF carries them, else a neutral 0.
    exp_comp = float(getattr(meta, "exposure_comp", 0.0) or 0.0) if meta else 0.0
    flash = 1.0 if (meta and getattr(meta, "flash", False)) else 0.0
    parts.append(np.array([np.clip(exp_comp / 3.0, -2, 2), flash], dtype=np.float32))
    names += ["meta_exposure_comp", "meta_flash_fired"]
    return np.concatenate(parts).astype(np.float32), names


# --------------------------------------------------------------------------------------- #
# GROUP: histograms + moments + clipping + colorfulness.
# --------------------------------------------------------------------------------------- #
def _hist(channel: np.ndarray, bins: int, lo: float, hi: float, prefix: str) -> NamedVec:
    h, _ = np.histogram(channel, bins=bins, range=(lo, hi))
    h = h.astype(np.float32) / (channel.size + 1e-6)
    return h, [f"{prefix}_{i}" for i in range(bins)]


def _hist_u8(channel: np.ndarray, bins: int, divisor: float, prefix: str) -> NamedVec:
    # Count the 256 possible values once. Bin those values using the SAME float32
    # division and NumPy edges as the full-image path, including the rightmost edge.
    counts = np.bincount(channel.ravel(), minlength=256)
    values = np.arange(256, dtype=np.float32) / divisor
    h, _ = np.histogram(values, bins=bins, range=(0.0, 1.0), weights=counts)
    h = h.astype(np.float32) / (channel.size + 1e-6)
    return h, [f"{prefix}_{i}" for i in range(bins)]


def histogram_features(rgb01: np.ndarray, bins: int, quantized: bool = False) -> NamedVec:
    vals: List[np.ndarray] = []
    names: List[str] = []
    rgb8 = (rgb01 * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb8, cv2.COLOR_RGB2LAB)

    # RGB histograms in [0,1].
    for c, tag in enumerate("rgb"):
        v, n = (_hist_u8(rgb8[..., c], bins, 255.0, f"hist_{tag}") if quantized
                else _hist(rgb01[..., c], bins, 0.0, 1.0, f"hist_{tag}"))
        vals.append(v); names += n
    # HSV: H in [0,180], S,V in [0,255].
    for c, (tag, hi) in enumerate([("h", 180.0), ("s", 255.0), ("v", 255.0)]):
        v, n = _hist_u8(hsv[..., c], bins, hi, f"hist_hsv_{tag}")
        vals.append(v); names += n
    # LAB: all channels in [0,255] as OpenCV stores them.
    for c, tag in enumerate(["l", "a", "b"]):
        v, n = _hist_u8(lab[..., c], bins, 255.0, f"hist_lab_{tag}")
        vals.append(v); names += n

    # Per-channel moments: mean, median, variance, std (spec lists variance AND std).
    for c, tag in enumerate("rgb"):
        ch = rgb01[..., c]
        m = float(ch.mean()); md = float(np.median(ch)); var = float(ch.var())
        vals.append(np.array([m, md, var, float(np.sqrt(var))], dtype=np.float32))
        names += [f"moment_{tag}_mean", f"moment_{tag}_median",
                  f"moment_{tag}_var", f"moment_{tag}_std"]

    # Global stats: dynamic range, highlight/shadow clipping, saturation %, colorfulness.
    lum = _luminance(rgb01)
    p1, p99 = np.percentile(lum, [1, 99])
    dyn = float(p99 - p1)
    hi_clip = float((lum > 0.98).mean())
    lo_clip = float((lum < 0.02).mean())
    sat = float((hsv[..., 1].astype(np.float32) / 255.0).mean())            # mean HSV saturation
    # Hasler-Süsstrunk colorfulness (on 0..255).
    R, G, B = rgb8[..., 0].astype(np.float32), rgb8[..., 1].astype(np.float32), rgb8[..., 2].astype(np.float32)
    rg = R - G
    yb = 0.5 * (R + G) - B
    colorful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                     + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 255.0
    vals.append(np.array([dyn, hi_clip, lo_clip, sat, colorful], dtype=np.float32))
    names += ["stat_dynamic_range", "stat_highlight_clip", "stat_shadow_clip",
              "stat_saturation", "stat_colorfulness"]
    return np.concatenate(vals).astype(np.float32), names


# --------------------------------------------------------------------------------------- #
# GROUP: illuminant estimators (classic colour-constancy priors, as chromaticity).
# These are the physically meaningful WB features — each is a different guess at the scene
# illuminant, which is exactly what Temperature/Tint encode.
# --------------------------------------------------------------------------------------- #
def illuminant_features(rgb01: np.ndarray) -> NamedVec:
    vals: List[float] = []
    names: List[str] = []
    flat = rgb01.reshape(-1, 3)

    def add(tag: str, illum: Sequence[float]) -> None:
        r, b = _chroma(illum)
        vals.extend([r, b]); names.extend([f"illum_{tag}_r", f"illum_{tag}_b"])

    add("grayworld", flat.mean(axis=0))
    add("maxrgb", np.percentile(flat, 99, axis=0))                       # robust per-channel max
    # White patch: mean colour of the brightest 1% by luminance.
    lum = _luminance(rgb01).reshape(-1)
    k = max(1, int(0.01 * lum.size))
    bright = flat[np.argpartition(lum, -k)[-k:]]
    add("whitepatch", bright.mean(axis=0))
    # Shades of Gray (Minkowski p=6).
    p = 6.0
    sog = (np.mean(flat ** p, axis=0) + 1e-9) ** (1.0 / p)
    add("shadesofgray", sog)
    return np.asarray(vals, dtype=np.float32), names


# --------------------------------------------------------------------------------------- #
# GROUP: faces — mean skin colour/brightness/saturation. Zeros + face_present=0 when no
# face is found, so the column layout is identical whether or not a frame has a subject.
# --------------------------------------------------------------------------------------- #
_FACE_NAMES = ["face_present",
               "face_skin_r", "face_skin_g", "face_skin_b",
               "face_skin_L", "face_skin_a", "face_skin_lab_b",
               "face_skin_brightness", "face_skin_saturation"]


def face_features(rgb01: np.ndarray, boxes: Optional[Sequence[Box]]) -> NamedVec:
    if not boxes:
        return np.zeros(len(_FACE_NAMES), dtype=np.float32), list(_FACE_NAMES)
    h, w = rgb01.shape[:2]
    rgb8 = (rgb01 * 255.0).astype(np.uint8)
    # Use the largest face; take a central patch and keep skin-like pixels only.
    x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
    cx0, cy0 = int(x + 0.2 * bw), int(y + 0.25 * bh)
    cx1, cy1 = int(x + 0.8 * bw), int(y + 0.85 * bh)
    cx0, cy0 = max(0, cx0), max(0, cy0)
    cx1, cy1 = min(w, cx1), min(h, cy1)
    if cx1 <= cx0 or cy1 <= cy0:
        return np.zeros(len(_FACE_NAMES), dtype=np.float32), list(_FACE_NAMES)
    patch = rgb8[cy0:cy1, cx0:cx1]
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    skin = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 127)
    if skin.sum() < 20:
        skin = np.ones(cr.shape, dtype=bool)             # fall back to the whole patch
    sel = patch[skin].astype(np.float32) / 255.0
    mean_rgb = sel.mean(axis=0)
    lab = cv2.cvtColor((sel[None] * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32).mean(axis=0) / 255.0
    brightness = float(_luminance(sel[None])[0].mean())
    mx = sel.max(axis=1); mn = sel.min(axis=1)
    saturation = float(((mx - mn) / (mx + 1e-6)).mean())
    vals = np.array([1.0, *mean_rgb.tolist(), *lab.tolist(), brightness, saturation],
                    dtype=np.float32)
    return vals, list(_FACE_NAMES)


# --------------------------------------------------------------------------------------- #
# GROUP: neutral-candidate detection. Auto-find low-saturation mid-tone pixels (likely
# achromatic surfaces) and report their average colour + a confidence = how much of the
# frame qualified. A strong neutral cluster is a near-direct read on the illuminant.
# --------------------------------------------------------------------------------------- #
_NEUTRAL_NAMES = ["neutral_r", "neutral_g", "neutral_b",
                  "neutral_L", "neutral_a", "neutral_lab_b", "neutral_confidence"]


def neutral_features(rgb01: np.ndarray) -> NamedVec:
    rgb8 = (rgb01 * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    v = hsv[..., 2] / 255.0
    mask = (s < 0.18) & (v > 0.2) & (v < 0.92)
    conf = float(mask.mean())
    if mask.sum() < 25:
        return np.zeros(len(_NEUTRAL_NAMES), dtype=np.float32), list(_NEUTRAL_NAMES)
    sel = rgb01[mask]
    mean_rgb = sel.mean(axis=0)
    lab = cv2.cvtColor((sel[None] * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32).mean(axis=0) / 255.0
    vals = np.array([*mean_rgb.tolist(), *lab.tolist(), min(conf, 1.0)], dtype=np.float32)
    return vals, list(_NEUTRAL_NAMES)


# --------------------------------------------------------------------------------------- #
# GROUP: scene brightness — global / face / background luminance.
# --------------------------------------------------------------------------------------- #
def scene_brightness_features(rgb01: np.ndarray, boxes: Optional[Sequence[Box]]) -> NamedVec:
    lum = _luminance(rgb01)
    glob = float(lum.mean())
    face_lum, bg_lum = 0.0, glob
    if boxes:
        h, w = lum.shape
        m = np.zeros((h, w), dtype=bool)
        for (x, y, bw, bh) in boxes:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = True
        if m.any():
            face_lum = float(lum[m].mean())
        if (~m).any():
            bg_lum = float(lum[~m].mean())
    return (np.array([glob, face_lum, bg_lum], dtype=np.float32),
            ["scene_global_lum", "scene_face_lum", "scene_background_lum"])


# --------------------------------------------------------------------------------------- #
# The assembler. Owns the group order and, given the SAME FeatureConfig, always produces the
# same layout — which is what lets a trained model be reloaded and fed a matching vector.
# --------------------------------------------------------------------------------------- #
class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig,
                 cam_reg: Optional[CameraRegistry] = None,
                 lens_reg: Optional[LensRegistry] = None):
        self.cfg = cfg
        self.cam_reg = cam_reg
        self.lens_reg = lens_reg
        self._names: Optional[List[str]] = None

    def extract(self, rgb: np.ndarray, meta: Optional[CameraMetadata] = None,
                face_boxes: Optional[Sequence[Box]] = None) -> NamedVec:
        """Assemble the enabled groups into one (vector, names) pair."""
        rgb01 = _as_float01(rgb)
        g = self.cfg.groups
        vals: List[np.ndarray] = []
        names: List[str] = []

        def add(nv: NamedVec) -> None:
            v, n = nv
            vals.append(np.asarray(v, dtype=np.float32)); names.extend(n)

        if g.use_metadata:
            add(metadata_features(meta, self.cam_reg, self.lens_reg, self.cfg.include_lens))
        if g.use_histograms:
            add(histogram_features(rgb01, self.cfg.hist_bins, quantized=np.asarray(rgb).dtype == np.uint8))
        if g.use_illuminant:
            add(illuminant_features(rgb01))
        if g.use_faces:
            add(face_features(rgb01, face_boxes))
        if g.use_neutral_detector:
            add(neutral_features(rgb01))
        if g.use_scene_brightness:
            add(scene_brightness_features(rgb01, face_boxes))

        vec = np.concatenate(vals).astype(np.float32) if vals else np.zeros(0, np.float32)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        self._names = names
        return vec, names

    def feature_names(self) -> List[str]:
        """Names for the CURRENT config. Cheap to compute exactly once on a tiny dummy so a
        caller (importance, logging) can get the layout without decoding a real preview."""
        if self._names is None:
            dummy = np.zeros((8, 8, 3), dtype=np.uint8)
            self.extract(dummy, meta=None, face_boxes=None)
        return list(self._names or [])

    @property
    def dim(self) -> int:
        return len(self.feature_names())

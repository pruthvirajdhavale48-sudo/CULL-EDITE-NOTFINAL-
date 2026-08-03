"""Compact image feature extractor used by the style regressor.

The ConvNeXt-Tiny backbone (Module 3, torch) consumes raw pixels. But so the
pipeline can train and predict on machines without torch, we also extract a
fixed 48-dim hand-crafted feature vector (per-channel moments + histograms +
global stats). The numpy fallback regressor trains on THIS vector; the torch
model uses it only as an auxiliary input. Either way the WB target is a DELTA
from the camera's as-shot values (settled design).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

FEATURE_DIM = 48


def extract_features(image_path: str, size: int = 128) -> Optional[np.ndarray]:
    """Return a length-48 float32 feature vector from an image, or None."""
    try:
        with Image.open(image_path) as im:
            arr = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    except Exception:
        return None
    return features_from_array(arr)


def features_from_array(arr: np.ndarray) -> np.ndarray:
    """arr: HxWx3 in [0,1]. Deterministic 48-dim descriptor."""
    feats = []
    # per-channel mean, std, and 8-bin histogram => 3*(2+8) = 30
    for c in range(3):
        ch = arr[:, :, c]
        feats.append(ch.mean())
        feats.append(ch.std())
        h, _ = np.histogram(ch, bins=8, range=(0, 1))
        h = h.astype(np.float32) / (ch.size)
        feats.extend(h.tolist())
    # chroma / color-cast cues: channel ratios (robust to exposure) => 3
    r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
    eps = 1e-4
    feats.extend([r / (g + eps), b / (g + eps), (r + eps) / (b + eps)])
    # luminance mean/std, highlight & shadow fractions => 4
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    feats.extend([lum.mean(), lum.std(), float((lum > 0.95).mean()), float((lum < 0.05).mean())])
    # gray-world estimate (avg chroma in a*/b*-ish opponent space) => 2
    feats.append(float((arr[..., 0] - arr[..., 1]).mean()))  # red-green
    feats.append(float((arr[..., 2] - lum).mean()))          # blue-yellow-ish
    # warm/cool balance & saturation proxy => 2
    feats.append(float((r - b)))
    mx = arr.max(axis=2); mn = arr.min(axis=2)
    feats.append(float(((mx - mn) / (mx + eps)).mean()))
    v = np.asarray(feats, dtype=np.float32)
    # pad/trim to exactly FEATURE_DIM
    if v.shape[0] < FEATURE_DIM:
        v = np.concatenate([v, np.zeros(FEATURE_DIM - v.shape[0], dtype=np.float32)])
    return v[:FEATURE_DIM]


# --------------------------------------------------------------------------- #
# DINOv2 embedding — OPTIONAL feature source (upgrade rollout step a), flag-gated.
# 768-d self-supervised embedding, appended by SCHEMA_V3 only. Existing V1/V2 models never see it.
# --------------------------------------------------------------------------- #
DINOV2_DIM = 768
_DINO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DINO_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DINO_SIZE = 518


def dinov2_embed(image) -> Optional[np.ndarray]:
    """L2-normalised 768-d DINOv2 embedding, or None when the flag is off / weights absent / it
    fails. `image` may be a path or an HxWx3 array (uint8 or [0,1]). Cheap fallback: None -> the
    schema pads zeros, so a model can be TRAINED with DINOv2 columns even if a few frames miss it."""
    try:
        from .. import upgrade
        if not upgrade.enabled("dinov2_primary"):
            return None
        from .. import model_zoo
        sess = model_zoo.load_onnx("dinov2")
        if sess is None:
            return None
        import cv2
        if isinstance(image, str):
            bgr = cv2.imread(image)
            if bgr is None:
                return None
            arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            arr = np.asarray(image)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        x = cv2.resize(arr, (_DINO_SIZE, _DINO_SIZE)).astype(np.float32) / 255.0
        x = ((x - _DINO_MEAN) / _DINO_STD).transpose(2, 0, 1)[None]
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        v = np.asarray(out, dtype=np.float32).reshape(-1)[:DINOV2_DIM]
        return v / (np.linalg.norm(v) + 1e-6)
    except Exception:  # noqa: BLE001
        return None


# ======================================================================================
# FEATURE SCHEMA — versioned, so a model can never be fed the wrong vector.
#
# v1: the 48 image statistics above. Every model trained before 2026-07-17, including the
#     installed 62,225-photo one. Camera-BLIND.
# v2: v1 + camera one-hot + lens one-hot + shooting scalars. Camera-AWARE.
#
# WHY A SCHEMA OBJECT RATHER THAN A FLAG: the schema OWNS extraction, so "which version is
# this model" and "how do I build its input" cannot drift apart. A bare version int would
# let a v2 model be fed a v1 vector — dimensions would mismatch loudly if we were lucky,
# and pad silently to garbage if we were not (extract_features already pads to FEATURE_DIM,
# which is exactly the kind of helpful silence that hides a schema bug).
#
# The schema travels INSIDE the .npz with the weights. It must not live only in the
# manifest: the npz is what gets published and installed, and weights whose registry went
# missing are weights whose camera slots mean nothing.
# ======================================================================================
from dataclasses import dataclass, field           # noqa: E402
from typing import Dict, List                      # noqa: E402

SCHEMA_V1 = 1
SCHEMA_V2 = 2
SCHEMA_V3 = 3                 # V2 + optional DINOv2 embedding (upgrade rollout step a)
CURRENT_SCHEMA = SCHEMA_V2    # default stays V2 — V3 is opt-in via use_dinov2 for the A/B measurement


@dataclass
class FeatureSchema:
    version: int = SCHEMA_V1
    camera_slots: Dict[str, int] = field(default_factory=dict)
    lens_slots: Dict[str, int] = field(default_factory=dict)
    # Explicit one-hot widths. None = legacy fixed width (24 / 16), which is what every
    # schema saved before self-sizing registries means.
    n_camera_slots: Optional[int] = None
    n_lens_slots: Optional[int] = None
    # Whether the LENS one-hot is part of the vector at all.
    #
    # MEASURED (tools/experiment_lens_support.py, held out on kishor 3, 400 bootstrap
    # resamples): including the lens columns costs +16 K of temperature error
    # (419 -> 435 K) and is worse in 94% of resamples, while adding ~120 dimensions.
    # Tint is flat across every configuration (5.98-6.08), i.e. noise. Minimum-support
    # filtering did not rescue them either — 14 lenses scored no better than none.
    # Not deleted: the encoder still works and can be switched back on for a body of
    # data where lens identity does carry signal. Defaults TRUE so that loading any
    # previously saved schema reproduces its exact dimensions; training turns it off.
    use_lens: bool = True
    # Append the 768-d DINOv2 embedding (SCHEMA_V3). Default OFF so V1/V2 models are unchanged; a
    # NEW V3 model turns it on for the benchmark A/B. Dimensions are owned by the schema as always.
    use_dinov2: bool = False

    # --- identity ---
    @property
    def dim(self) -> int:
        """Total feature width. The camera/lens halves are sized by their REGISTRIES, not
        by a fixed constant, so a catalog with 31 bodies gets 31 columns instead of
        silently dropping 8 of them. A schema saved before registries were self-sizing
        carries no width, and `_registries()` then falls back to the legacy constants — so
        an already-trained model keeps its exact dimensions and its weights stay valid."""
        if self.version < SCHEMA_V2:
            return FEATURE_DIM
        from .camera import SCALAR_DIM
        cr, lr = self._registries()
        lens_w = lr.width if self.use_lens else 0
        d = FEATURE_DIM + cr.width + lens_w + SCALAR_DIM
        if self.use_dinov2:
            d += DINOV2_DIM
        return d

    def _registries(self):
        """The (camera, lens) registries this schema encodes with. Built once per call
        site rather than cached, because a schema is cheap and mutating one mid-run would
        be a far nastier bug than rebuilding a dict."""
        from .camera import CameraRegistry, LensRegistry
        return (CameraRegistry(slots=self.camera_slots, n_slots=self.n_camera_slots),
                LensRegistry(slots=self.lens_slots, n_slots=self.n_lens_slots))

    @property
    def camera_aware(self) -> bool:
        return self.version >= SCHEMA_V2

    def names(self) -> List[str]:
        """Human-readable feature names — for debugging a model years from now."""
        out = [f"img_{i}" for i in range(FEATURE_DIM)]
        if self.camera_aware:
            cr, lr = self._registries()
            # Name the slot after the body it encodes — debugging a model years from now
            # means asking "which camera is column 57", and a bare index can't answer.
            inv_c = {v: k for k, v in self.camera_slots.items()}
            inv_l = {v: k for k, v in self.lens_slots.items()}
            out += [f"cam_{inv_c.get(i, 'unseen')}" for i in range(cr.width)]
            if self.use_lens:
                out += [f"lens_{inv_l.get(i, 'unseen')}" for i in range(lr.width)]
            out += ["iso", "aperture", "focal", "shutter"]
        return out

    # --- extraction ---
    def extract(self, image_path, meta=None):
        """The ONE place a feature vector is built. v1 ignores `meta` entirely, so an old
        model is bit-identical to what it trained on."""
        base = extract_features(image_path)
        if base is None:
            return None
        dv = dinov2_embed(image_path) if self.use_dinov2 else None
        return self.extend(base, meta, dinov2=dv)

    def extend(self, image_feats, meta=None, dinov2=None):
        """Attach the camera half to an already-extracted 48-dim image vector (the
        training path already has one and must not decode the preview twice). `dinov2` is the
        optional embedding (SCHEMA_V3); None pads zeros so a missing frame can't break the width."""
        import numpy as _np
        if not self.camera_aware:
            return _np.asarray(image_feats, dtype=_np.float32)
        from .camera import camera_features, lens_features, scalar_features
        cr, lr = self._registries()
        parts = [_np.asarray(image_feats, dtype=_np.float32), camera_features(meta, cr)]
        if self.use_lens:
            parts.append(lens_features(meta, lr))
        parts.append(scalar_features(meta))
        if self.use_dinov2:
            dv = _np.zeros(DINOV2_DIM, _np.float32) if dinov2 is None \
                else _np.asarray(dinov2, _np.float32).reshape(-1)[:DINOV2_DIM]
            if dv.shape[0] < DINOV2_DIM:
                dv = _np.concatenate([dv, _np.zeros(DINOV2_DIM - dv.shape[0], _np.float32)])
            parts.append(dv)
        return _np.concatenate(parts).astype(_np.float32)

    # --- persistence ---
    def to_dict(self) -> dict:
        return {"version": self.version, "dim": self.dim,
                "camera_slots": self.camera_slots, "lens_slots": self.lens_slots,
                "n_camera_slots": self.n_camera_slots, "n_lens_slots": self.n_lens_slots,
                "use_lens": self.use_lens}

    @classmethod
    def from_dict(cls, d) -> "FeatureSchema":
        d = d or {}
        nc, nl = d.get("n_camera_slots"), d.get("n_lens_slots")
        return cls(version=int(d.get("version", SCHEMA_V1)),
                   camera_slots=dict(d.get("camera_slots") or {}),
                   lens_slots=dict(d.get("lens_slots") or {}),
                   n_camera_slots=int(nc) if nc is not None else None,
                   n_lens_slots=int(nl) if nl is not None else None,
                   # Absent => a schema saved before the lens columns were measured, which
                   # DID include them. Defaulting True keeps its dimensions exact.
                   use_lens=bool(d.get("use_lens", True)))

    @classmethod
    def for_dim(cls, dim: int) -> "FeatureSchema":
        """Best-effort schema for a model that carries none (every model trained before
        schemas existed). A 48-dim model is v1 by definition; anything else we refuse to
        guess about, because guessing a registry would silently map camera slots wrong."""
        return cls(version=SCHEMA_V1) if dim == FEATURE_DIM else cls(version=SCHEMA_V1)

"""Vision-encoder abstraction — the feature backbone for culling & style.

Architecture (Imagen/Aftershoot-style):

    RAW/preview -> Vision Encoder (DINOv2 / SigLIP2) -> feature vector
                -> Fusion network -> per-attribute heads -> Lightroom parameters

`encode()` returns a feature vector, preferring the strongest available encoder:
    1. DINOv2  (self-supervised, best general features)
    2. SigLIP2 (adds scene/semantic understanding)
    3. classical 48-dim descriptor (features.py) — always available, torch-free.

All model handles come from model_zoo (no direct loads). When neither neural
encoder is present, the classical descriptor keeps the whole pipeline runnable
and the numpy regressor trains on it. Dropping the ONNX weights in swaps the
encoder in with no other code change.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from PIL import Image

from .. import model_zoo
from .features import FEATURE_DIM, extract_features, features_from_array

log = logging.getLogger("cullandedit.encoders")

# Preference order — first available wins.
_PRIORITY = ["dinov2", "siglip2"]


def active_encoder() -> str:
    for name in _PRIORITY:
        if model_zoo.is_available(name) and model_zoo.load_onnx(name) is not None:
            return name
    return "classical"


# DINOv2 and SigLIP2 are both trained on ImageNet-normalised input. Feeding plain [0,1]
# pixels puts the image off-distribution and degrades every embedding — which is what this
# module did until 2026-07-21. Kept as named constants so it is obvious this is the model's
# contract and not an arbitrary scaling.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Set CULLEDIT_ENCODER_NORM=0 to reproduce the old un-normalised behaviour (only useful
# for comparing against embeddings cached before the fix).
_NORMALISE = os.environ.get("CULLEDIT_ENCODER_NORM", "1") == "1"


def _prep(path: str, size: int) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        if _NORMALISE:
            chw = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
        return chw[None, ...]
    except Exception:
        return None


def encode_with_name(image_path: str):
    """(vector, encoder_name) — WHICH encoder produced it, not just the numbers.

    `encode()` walks a priority list and silently falls through to the next encoder when
    one throws, so its return value can change DIMENSION from image to image: measured on
    a 4,485-photo run, 4,484 came back 768-dim (DINOv2) and one came back 1,152-dim
    (SigLIP2, after DINOv2 failed on that single file). A caller stacking those into a
    matrix crashes; a caller that reshapes or pads would silently train on two different
    representations. Callers that need a consistent space must use this and check the
    name — `encode()` keeps its exact old behaviour for everything already using it.
    """
    for name in _PRIORITY:
        sess = model_zoo.load_onnx(name)
        if sess is None:
            continue
        chw = _prep(image_path, 518 if name == "dinov2" else 384)
        if chw is None:
            return extract_features(image_path), "classical"
        try:
            out = model_zoo.run_onnx(name, sess, {sess.get_inputs()[0].name: chw})[0]
            return np.asarray(out, dtype=np.float32).reshape(-1), name
        except Exception as e:
            log.debug("%s encode failed (%s); falling back", name, e)
    return extract_features(image_path), "classical"


def encode(image_path: str) -> Optional[np.ndarray]:
    """Return a feature vector for an image using the best available encoder.

    NOTE: the returned vector's DIMENSION depends on which encoder succeeded — see
    `encode_with_name` if you need a consistent feature space.
    """
    for name in _PRIORITY:
        sess = model_zoo.load_onnx(name)
        if sess is None:
            continue
        chw = _prep(image_path, 518 if name == "dinov2" else 384)
        if chw is None:
            return extract_features(image_path)
        try:
            out = model_zoo.run_onnx(name, sess, {sess.get_inputs()[0].name: chw})[0]
            return np.asarray(out, dtype=np.float32).reshape(-1)
        except Exception as e:
            log.debug("%s encode failed (%s); falling back", name, e)
    # classical fallback (torch-free, always works)
    return extract_features(image_path)


def encode_array(arr: np.ndarray) -> np.ndarray:
    """Classical-descriptor encode of an in-memory RGB [0,1] array."""
    return features_from_array(arr)

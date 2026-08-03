"""No-reference image-quality / aesthetic models — correct per-model inference.

Four learned assessors, each with its OWN pre/post-processing (the previous code took a raw
`output.mean()`, which is wrong for every one of them):

  - NIMA   : 10-way aesthetic distribution -> mean opinion score in [1,10].
  - MUSIQ  : multi-scale transformer -> a single technical MOS, normalised to [0,1].
  - MANIQA : transformer IQA -> a single perceptual-quality score in [0,1].
  - AIMv2  : an ENCODER (Apple), not a scorer — it yields a feature vector. It contributes a
             score ONLY when an aesthetic head trained on those features is present; otherwise
             it stays a feature source (honest: no fabricated score, same policy as DINOv2).

Every model is optional and loaded through `model_zoo`; a missing weight returns None and the
ensemble simply drops that member. Nothing here decides an edit — these judge an image.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.quality.iqa")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep(rgb: np.ndarray, size: int, normalize: bool) -> np.ndarray:
    """RGB uint8 -> NCHW float32 at `size`, optionally ImageNet-normalised."""
    import cv2
    x = cv2.resize(rgb, (size, size)).astype(np.float32) / 255.0
    if normalize:
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(x, (2, 0, 1))[None].astype(np.float32)


def _input_size(sess, default: int = 224) -> int:
    try:
        shp = sess.get_inputs()[0].shape
        if len(shp) == 4 and isinstance(shp[2], int) and shp[2] > 0:
            return int(shp[2])
    except Exception:                                    # noqa: BLE001
        pass
    return default


# --------------------------------------------------------------------------------------- #
def nima_score(rgb: np.ndarray) -> Optional[float]:
    """NIMA aesthetic mean opinion score in [1,10], or None."""
    try:
        from .. import model_zoo
        sess = model_zoo.load_onnx("nima")
        if sess is None:
            return None
        x = _prep(rgb, _input_size(sess, 224), normalize=True)
        out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0]).reshape(-1)
        if out.size >= 10:                               # 10-bin distribution -> expected score
            p = out[:10]
            p = p / (p.sum() + 1e-6)
            return float(np.dot(p, np.arange(1, 11)))
        return float(np.clip(out.mean() * (10.0 if out.mean() <= 1.0 else 1.0), 1.0, 10.0))
    except Exception as e:                               # noqa: BLE001
        log.debug("NIMA failed: %s", e)
        return None


def musiq_score(rgb: np.ndarray) -> Optional[float]:
    """MUSIQ technical quality normalised to [0,1] (raw MOS is typically 0..100), or None."""
    try:
        from .. import model_zoo
        sess = model_zoo.load_onnx("musiq")
        if sess is None:
            return None
        x = _prep(rgb, _input_size(sess, 224), normalize=False)
        out = float(np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0]).reshape(-1)[0])
        return float(np.clip(out / 100.0 if out > 1.5 else out, 0.0, 1.0))
    except Exception as e:                               # noqa: BLE001
        log.debug("MUSIQ failed: %s", e)
        return None


def maniqa_score(rgb: np.ndarray) -> Optional[float]:
    """MANIQA perceptual quality in [0,1], or None."""
    try:
        from .. import model_zoo
        sess = model_zoo.load_onnx("maniqa")
        if sess is None:
            return None
        x = _prep(rgb, _input_size(sess, 224), normalize=True)
        out = float(np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0]).reshape(-1)[0])
        return float(np.clip(out / 100.0 if out > 1.5 else out, 0.0, 1.0))
    except Exception as e:                               # noqa: BLE001
        log.debug("MANIQA failed: %s", e)
        return None


def aimv2_embed(rgb: np.ndarray) -> Optional[np.ndarray]:
    """AIMv2 feature vector (L2-normalised), or None. An ENCODER, not a scorer — a consumer
    must train a head on these to turn them into a score (kept honest, like DINOv2)."""
    try:
        from .. import model_zoo
        sess = model_zoo.load_onnx("aimv2")
        if sess is None:
            return None
        x = _prep(rgb, _input_size(sess, 224), normalize=True)
        out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0]).reshape(-1)
        return out / (np.linalg.norm(out) + 1e-6)
    except Exception as e:                               # noqa: BLE001
        log.debug("AIMv2 failed: %s", e)
        return None

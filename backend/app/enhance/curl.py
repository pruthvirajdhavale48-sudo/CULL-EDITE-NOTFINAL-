"""CURL — Neural Curve Layers for global image enhancement (trained on MIT-Adobe FiveK).

CURL learns global RGB / Lab / HSV curve adjustments an expert retoucher would apply — the
FiveK "expert C" look. Here it is an OPTIONAL, flag-gated enhancer (`curl_enhance`): given a
rendered RGB image it returns an enhanced RGB image. When the flag is off or the weight is
absent it returns the input UNCHANGED, so the existing develop pipeline is never disturbed.

It is a CREATIVE global grade, applied AFTER exposure/WB/tone — it never predicts or overrides
a Lightroom slider, and (like every learned addition here) it must beat the develop benchmark
before it is trusted on real output.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.enhance.curl")


def curl_available() -> bool:
    """True only when the flag is on AND the weight resolves — otherwise enhancement is a no-op."""
    try:
        from .. import model_zoo, upgrade
        return upgrade.active("curl_enhance") and model_zoo.is_available("curl")
    except Exception:                                    # noqa: BLE001
        return False


def enhance_curl(rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Return a CURL-enhanced copy of `rgb` (uint8 HxWx3), or the input unchanged if CURL is
    unavailable. `strength` in [0,1] blends toward the enhanced result (1.0 = full CURL)."""
    if not curl_available():
        return rgb
    try:
        import cv2
        from .. import model_zoo
        sess = model_zoo.load_onnx("curl")
        if sess is None:
            return rgb
        inp = sess.get_inputs()[0]
        shp = inp.shape
        size = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) and shp[2] > 0 else 512
        h0, w0 = rgb.shape[:2]
        x = cv2.resize(rgb, (size, size)).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
        out = np.asarray(sess.run(None, {inp.name: x})[0]).reshape(3, size, size)
        out = np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0)
        enhanced = cv2.resize((out * 255.0).astype(np.uint8), (w0, h0))
        s = float(np.clip(strength, 0.0, 1.0))
        if s >= 1.0:
            return enhanced
        return np.clip(rgb.astype(np.float32) * (1 - s) + enhanced.astype(np.float32) * s,
                       0, 255).astype(np.uint8)
    except Exception as e:                               # noqa: BLE001
        log.debug("CURL enhance failed (%s); passthrough", e)
        return rgb

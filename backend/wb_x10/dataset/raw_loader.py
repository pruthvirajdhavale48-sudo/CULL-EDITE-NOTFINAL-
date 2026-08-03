"""RAW loader (spec §1) — LINEAR 16-bit RGB, no gamma / sharpening / AWB / colour enhancement.

Uses rawpy (LibRaw). Supports CR2/CR3/NEF/ARW/RAF/DNG/ORF. The point of white balance is to
measure the SENSOR's response to the scene light, so the decode must NOT apply any white balance
or tone: `user_wb=[1,1,1,1]` (unity, no AWB), linear output (`gamma=(1,1)`, `no_auto_bright`),
16-bit, no sharpening. Embedded JPEG previews are NEVER used for prediction (they are already
white-balanced and tone-mapped) — this function always demosaics the raw sensor data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".dng", ".orf"}


def is_raw(path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def load_raw_linear(path, half_size: bool = True, max_px: Optional[int] = 1024) -> Optional[np.ndarray]:
    """Linear 16-bit RGB (H,W,3) from a RAW file — no WB, no gamma, no sharpening. None on failure.

    `half_size` halves demosaic cost (plenty for WB, which needs colour ratios not detail);
    `max_px` optionally downsizes the long edge afterwards for speed.
    """
    p = Path(path)
    if not p.is_file() or not is_raw(p):
        return None
    try:
        import rawpy
        with rawpy.imread(str(p)) as raw:
            rgb = raw.postprocess(
                gamma=(1, 1),                    # LINEAR — no gamma
                no_auto_bright=True,             # no auto exposure
                output_bps=16,                   # 16-bit
                use_camera_wb=False,             # NO camera AWB
                use_auto_wb=False,               # NO auto WB
                user_wb=[1.0, 1.0, 1.0, 1.0],    # unity WB = raw sensor response
                half_size=half_size,
                output_color=rawpy.ColorSpace.raw,   # no colour-space enhancement
                fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
            )
    except Exception:                            # noqa: BLE001
        return None
    if max_px and max(rgb.shape[:2]) > max_px:
        import cv2
        s = max_px / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * s), int(rgb.shape[0] * s)),
                         interpolation=cv2.INTER_AREA)
    return rgb


def to_uint8_for_encoders(linear16: np.ndarray) -> np.ndarray:
    """A display-ish 8-bit view of the LINEAR raw, ONLY for feeding the frozen DINOv2/SigLIP2
    backbones (which expect natural-looking sRGB). The WB TARGET and illuminant features are
    computed from the linear data; this is purely to make the semantic encoders see a normal image.
    """
    x = linear16.astype(np.float32) / 65535.0
    x = np.clip(x / (np.percentile(x, 99.5) + 1e-6), 0, 1)   # simple exposure normalise
    x = np.power(x, 1 / 2.2)                                  # approx sRGB for the encoders only
    return (x * 255).astype(np.uint8)

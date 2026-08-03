"""Input validation and tensor preparation (STEP 5, 10)."""
from __future__ import annotations

import numpy as np

from .utils import InvalidImageError

# P3M-Net expects ImageNet-normalised RGB, spatial dims a multiple of 32.
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_ALIGN = 32


def validate(image) -> np.ndarray:
    """Return a contiguous HxWx3 uint8 RGB array, or raise InvalidImageError."""
    if image is None:
        raise InvalidImageError("image is None")
    arr = np.asarray(image)
    if arr.ndim == 2:                       # grayscale -> RGB
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise InvalidImageError(f"expected HxWx3 image, got shape {arr.shape}")
    if arr.shape[2] == 4:                    # drop alpha
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8) if arr.max() > 1.5 \
            else (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise InvalidImageError(f"image too small: {arr.shape[:2]}")
    return np.ascontiguousarray(arr)


def to_tensor(image_rgb: np.ndarray, long_edge: int):
    """Resize the SOURCE image to ~long_edge (dims aligned to 32) and return a normalised
    [1,3,H,W] float tensor plus the working size used."""
    import cv2
    import torch
    h, w = image_rgb.shape[:2]
    scale = long_edge / max(h, w)
    rw = max(_ALIGN, int(round(w * scale / _ALIGN) * _ALIGN))
    rh = max(_ALIGN, int(round(h * scale / _ALIGN) * _ALIGN))
    img = cv2.resize(image_rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x = ((img.astype(np.float32) / 255.0) - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1))[None], (rw, rh)

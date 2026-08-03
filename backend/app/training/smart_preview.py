"""Smart Preview (.lrdata) decoding with UNITY white balance.

Lightroom Smart Previews are lossy DNGs stored inside a `<catalog> Smart
Previews.lrdata` package, keyed by a hashed path. We must decode them with
UNITY WB multipliers (1,1,1,1) so the network sees SENSOR-REFERRED color, not
Adobe's rendered interpretation (settled design — otherwise the model learns
Adobe's WB, not the sensor's).

Real decode requires a DNG-capable decoder (rawpy/libraw) applied with
user_wb=[1,1,1,1] and no auto-bright. When that stack is unavailable we fall
back to the embedded preview (already rendered) and flag `unity=False` so the
caller can down-weight the sample. For fully synthetic tests, images are
provided directly and this module is bypassed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger("cullandedit.smart_preview")


@dataclass
class DecodedPreview:
    array: np.ndarray  # HxWx3 float32 in [0,1]
    unity: bool        # True iff decoded with unity WB (sensor-referred)


def find_smart_preview(lrdata_dir: Path, basename: str) -> Optional[Path]:
    """Locate a Smart Preview DNG for an image basename inside the .lrdata dir."""
    if not lrdata_dir.is_dir():
        return None
    # Smart previews are named <hash>.dng in sharded subfolders; match by stem.
    for p in lrdata_dir.rglob("*.dng"):
        if p.stem.lower().startswith(basename.lower()):
            return p
    return None


def decode_unity_wb(dng_path: Path) -> Optional[DecodedPreview]:
    """Decode a Smart Preview DNG with unity WB. Falls back to embedded preview."""
    # Preferred path: libraw/rawpy with unity multipliers.
    try:
        import rawpy  # type: ignore
        with rawpy.imread(str(dng_path)) as raw:
            rgb = raw.postprocess(
                user_wb=[1.0, 1.0, 1.0, 1.0],   # UNITY WB — sensor-referred
                no_auto_bright=True,
                output_bps=8,
                gamma=(1, 1),
            )
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return DecodedPreview(arr, unity=True)
    except Exception as e:
        log.debug("rawpy unity decode unavailable (%s); using embedded preview", e)

    # Fallback: read whatever PIL can (rendered preview) — NOT unity, flagged.
    try:
        with Image.open(dng_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return DecodedPreview(arr, unity=False)
    except Exception:
        return None

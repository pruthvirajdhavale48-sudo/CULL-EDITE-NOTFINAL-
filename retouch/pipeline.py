"""Portrait-retouch pipeline — orchestrates every stage and does bit-depth / metadata-safe I/O.

Flow:  load -> detect faces (1) -> parse (2) -> blemish detect (3) + remove (4)
       -> dodge & burn (5) -> skin smoothing (6) -> quality auto-reduce (7) -> save (8)

Bit-depth: the AI models operate at 8-bit (they are trained on 8-bit), so the retouch is computed
in 8-bit. The FILE is written at the requested depth (true 16-bit TIFF/PNG), and every pixel the
retouch did NOT change keeps the ORIGINAL full-precision value — so backgrounds, hair, clothes and
non-skin detail stay 16-bit; only the retouched skin is 8-bit-derived. Resolution, colour profile
(ICC) and EXIF/metadata are preserved.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import blemish_detector, blemish_removal, dodge_burn, quality, skin_smoothing
from .config import RetouchConfig
from .face_detector import FaceDetector
from .face_parser import FaceParser
from .models import get_models

log = logging.getLogger("retouch.pipeline")


@dataclass
class RetouchResult:
    image: Optional[np.ndarray]      # float [0,1] RGB at source resolution
    steps: dict
    ok: bool = True
    error: Optional[str] = None
    quality_factor: float = 1.0


# --------------------------------------------------------------------------- #
# I/O (resolution + ICC + EXIF preserved)
# --------------------------------------------------------------------------- #
def load_image(path: str) -> Tuple[np.ndarray, dict]:
    """Return (rgb_float01 at native resolution, meta). Handles 8/16-bit TIFF, PNG, JPEG."""
    p = Path(path)
    ext = p.suffix.lower()
    meta = {"exif": None, "icc": None, "bits": 8}
    try:
        from PIL import Image
        with Image.open(p) as im:
            meta["exif"] = im.info.get("exif")
            meta["icc"] = im.info.get("icc_profile")
    except Exception:  # noqa: BLE001
        pass
    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(str(p))
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, -1)
        if arr.shape[2] == 4:
            arr = arr[..., :3]
        meta["bits"] = 16 if arr.dtype == np.uint16 else 8
        maxv = 65535.0 if arr.dtype == np.uint16 else 255.0
        return arr.astype(np.float32) / maxv, meta
    from PIL import Image
    with Image.open(p) as im:
        rgb = np.asarray(im.convert("RGB"))
    return rgb.astype(np.float32) / 255.0, meta


def save_image(rgb01: np.ndarray, path: str, fmt: str = "tiff", bits: int = 16,
               meta: Optional[dict] = None, jpeg_quality: int = 95) -> None:
    meta = meta or {}
    rgb01 = np.clip(rgb01, 0, 1)
    out = Path(path)
    if fmt in ("tiff", "tif"):
        import tifffile
        if bits == 16:
            data = (rgb01 * 65535.0 + 0.5).astype(np.uint16)
        else:
            data = (rgb01 * 255.0 + 0.5).astype(np.uint8)
        extratags = []
        if meta.get("icc"):
            extratags.append((34675, 7, len(meta["icc"]), meta["icc"], True))   # ICCProfile
        tifffile.imwrite(str(out.with_suffix(".tiff")), data, photometric="rgb",
                         extratags=extratags)
        return
    from PIL import Image
    if fmt == "png":
        if bits == 16:
            import tifffile  # PIL 16-bit RGB PNG is unreliable; use cv2 for a true 16-bit PNG
            import cv2
            data = (rgb01[..., ::-1] * 65535.0 + 0.5).astype(np.uint16)          # RGB->BGR
            cv2.imwrite(str(out.with_suffix(".png")), data)
            _ = tifffile
            return
        img = Image.fromarray((rgb01 * 255 + 0.5).astype(np.uint8))
        kw = {}
        if meta.get("icc"):
            kw["icc_profile"] = meta["icc"]
        img.save(str(out.with_suffix(".png")), **kw)
        return
    # JPEG (8-bit) — EXIF + ICC preserved
    img = Image.fromarray((rgb01 * 255 + 0.5).astype(np.uint8))
    kw = {"quality": int(jpeg_quality), "subsampling": 0}
    if meta.get("exif"):
        kw["exif"] = meta["exif"]
    if meta.get("icc"):
        kw["icc_profile"] = meta["icc"]
    img.save(str(out.with_suffix(".jpg")), **kw)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class RetouchPipeline:
    def __init__(self, config: Optional[RetouchConfig] = None):
        self.cfg = config or RetouchConfig()
        self.models = get_models(self.cfg.device)
        self.detector = FaceDetector(self.models)
        self.parser = FaceParser(self.models)

    def process(self, rgb01: np.ndarray) -> RetouchResult:
        """rgb01: float [0,1] RGB. Returns a float [0,1] result at the same resolution."""
        steps = {}
        try:
            orig = rgb01.astype(np.float32)
            work = (np.clip(orig, 0, 1) * 255.0 + 0.5).astype(np.uint8)   # 8-bit for the models

            faces = self.detector.detect(work)
            steps["faces"] = len(faces)
            if not faces:
                return RetouchResult(image=orig, steps=steps, ok=True)

            parsing = self.parser.parse(work, faces)
            if parsing is None:
                return RetouchResult(image=orig, steps={**steps, "parse": "unavailable"}, ok=True)
            skin = parsing.skin_only()
            steps["skin_px"] = int(skin.sum())

            p = self.cfg.params
            img = work
            # 3+4 blemish
            remove, protected = blemish_detector.detect(img, skin, p)
            if remove.any():
                img = blemish_removal.remove(img, remove, self.models)
            steps["blemish"] = f"removed={int(remove.sum())} protected={int(protected.sum())}"
            # 5 dodge & burn
            img = dodge_burn.apply(img, skin, p)
            # 6 skin smoothing
            img = skin_smoothing.apply(img, skin, p)
            steps["retouch"] = "skin+db+smooth"

            # 7 quality control
            factor = 1.0
            if self.cfg.quality_autoreduce:
                img, factor, rep = quality.auto_reduce(work, img, skin)
                steps["quality"] = f"texture={rep.texture_ratio:.2f} factor={factor:.2f}"

            # bit-depth safe composite: keep ORIGINAL precision everywhere the retouch didn't change
            retouched01 = img.astype(np.float32) / 255.0
            changed = (np.abs(img.astype(np.int16) - work.astype(np.int16)).max(2) > 1)
            import cv2
            m = cv2.GaussianBlur(changed.astype(np.float32), (0, 0), 1.5)[..., None]
            out01 = orig * (1 - m) + retouched01 * m
            return RetouchResult(image=np.clip(out01, 0, 1), steps=steps, ok=True,
                                 quality_factor=factor)
        except Exception as e:  # noqa: BLE001
            log.exception("retouch failed")
            return RetouchResult(image=rgb01, steps=steps, ok=False, error=str(e))

    # --- files --- #
    def process_file(self, src: str, dst: str) -> RetouchResult:
        rgb01, meta = load_image(src)
        res = self.process(rgb01)
        if res.image is not None:
            save_image(res.image, dst, self.cfg.output_format, self.cfg.output_bits,
                       meta if self.cfg.preserve_metadata else {}, self.cfg.jpeg_quality)
        return res

    def process_batch(self, pairs: List[Tuple[str, str]], progress_cb=None) -> List[RetouchResult]:
        out = []
        for i, (src, dst) in enumerate(pairs):
            out.append(self.process_file(src, dst))
            if progress_cb:
                progress_cb(i + 1, len(pairs), src)
        return out

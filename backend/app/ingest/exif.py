"""exiftool wrapper — all metadata reads go through here.

Batch-extracts the Canon R6 WB tags required by the delta model plus standard
capture EXIF, and extracts the embedded JPEG preview (we NEVER decode the full
RAW for culling/clustering/refinement — only the embedded preview).
"""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ..config import EXIFTOOL_BIN
from .job_model import Frame, WBAsShot

log = logging.getLogger("cullandedit.exif")

# The Canon WB tags live in MakerNotes, which are SLOW to parse on CR3. They are
# only needed later (WB resolution), so we keep them out of the import hot path.
_WB_TAGS = [
    "-ColorTempAsShot",
    "-ColorTempMeasured",
    "-WB_RGGBLevelsAsShot",
    # The camera's own AWB reading of the scene. Recorded even when the photographer
    # locks a manual Kelvin — which is the only case where it matters, because then the
    # as-shot value is a constant that says nothing about the light.
    "-WB_RGGBLevelsMeasured",
] + [
    # The camera's NEUTRAL WB presets. These are the calibration that cancels the tint
    # error in our conversion: they carry no green/magenta shift by design, so whatever
    # tint we compute for them is our own bias at that temperature (see kelvin.tint_bias).
    # Canon spells them RGGB, Sony RGB — ask for both and use whichever the file has.
    f"-WB_{ch}Levels{preset}"
    for ch in ("RGGB", "RGB")
    for preset in ("Tungsten", "Daylight", "Cloudy", "Shade", "Flash")
]

# Names of the preset tags, in the order above.
_WB_PRESET_TAGS = [f"WB_{ch}Levels{p}"
                   for ch in ("RGGB", "RGB")
                   for p in ("Tungsten", "Daylight", "Cloudy", "Shade", "Flash")]
# Fast tags — all in the main IFD, cheap to read even with -fast2.
_FAST_TAGS = [
    "-ISO",
    "-ShutterSpeed",
    "-Aperture",
    "-LensModel",
    # The BODY. Feature schema v2 one-hots this: measured on 62,225 of the photographer's
    # own edits, two bodies in the SAME 10-min window get temperatures 501 K apart vs an
    # 82 K noise floor (6.1x, p ~ 0). A camera-blind model must average that away.
    "-Model",
    "-DateTimeOriginal",
    "-SubSecDateTimeOriginal",
    "-Orientation#",  # numeric orientation
    "-FileName",
]
_TAGS = _WB_TAGS + _FAST_TAGS  # full set (used when fast=False)

RAW_EXTS = {".cr3", ".cr2", ".dng", ".nef", ".arw", ".raf", ".rw2"}


def exiftool_available() -> bool:
    return shutil.which(EXIFTOOL_BIN) is not None


def _parse_epoch(dt_str: Optional[str]) -> Optional[float]:
    if not dt_str:
        return None
    s = dt_str.strip()
    # Lightroom catalog captureTime is ISO-8601: "2026-07-10T23:17:03.880". Try it first
    # so catalog culls get real timestamps (burst grouping depends on them).
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    # exiftool default: "2024:06:15 14:32:01" possibly with subsec / tz.
    for fmt in ("%Y:%m:%d %H:%M:%S.%f", "%Y:%m:%d %H:%M:%S"):
        try:
            base = s.split("+")[0].split("-", 0)[0]  # drop tz suffix if present
            return datetime.strptime(base.strip(), fmt).timestamp()
        except ValueError:
            continue
    return None


def _to_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(str(v).split()[0])
    except (ValueError, IndexError):
        return None


def _parse_rggb(v) -> Optional[List[float]]:
    if v is None:
        return None
    try:
        parts = [float(x) for x in str(v).replace(",", " ").split()]
        return parts if parts else None
    except ValueError:
        return None


def read_batch(raw_paths: List[Path], fast: bool = False) -> Dict[str, dict]:
    """Return {absolute_raw_path: raw_exif_dict} for a batch of files.

    fast=True skips the slow Canon WB MakerNotes and uses -fast2 (main-IFD only)
    — used during import, where WB values aren't needed yet.
    """
    if not exiftool_available():
        log.warning("exiftool not found (%s) — metadata extraction skipped.", EXIFTOOL_BIN)
        return {}
    if not raw_paths:
        return {}
    if fast:
        cmd = [EXIFTOOL_BIN, "-j", "-n", "-fast2", *_FAST_TAGS] + [str(p) for p in raw_paths]
    else:
        cmd = [EXIFTOOL_BIN, "-j", "-n", *_TAGS] + [str(p) for p in raw_paths]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        # exiftool returns non-zero on warnings; still parse stdout if present.
        if not e.stdout:
            log.error("exiftool failed: %s", e.stderr)
            return {}
        out = e  # type: ignore
    try:
        records = json.loads(out.stdout)
    except json.JSONDecodeError:
        log.error("exiftool produced non-JSON output")
        return {}
    result = {}
    for rec in records:
        src = rec.get("SourceFile")
        if src:
            result[str(Path(src).resolve())] = rec
    return result


def read_wb_batch(raw_paths: List[Path]) -> Dict[str, dict]:
    """Read ONLY the Canon WB MakerNote tags (the slow ones), lazily, at
    WB-resolution time. Returns {absolute_path: {color_temp_as_shot, ...}}."""
    if not exiftool_available() or not raw_paths:
        return {}
    cmd = [EXIFTOOL_BIN, "-j", "-n", *_WB_TAGS] + [str(p) for p in raw_paths]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
        records = json.loads(out.stdout) if out.stdout else []
    except Exception:
        return {}
    result = {}
    for rec in records:
        src = rec.get("SourceFile")
        if not src:
            continue
        result[str(Path(src).resolve())] = {
            "color_temp_as_shot": _to_float(rec.get("ColorTempAsShot")),
            "color_temp_measured": _to_float(rec.get("ColorTempMeasured")),
            "rggb_levels_as_shot": _parse_rggb(rec.get("WB_RGGBLevelsAsShot")),
            "rggb_levels_measured": _parse_rggb(rec.get("WB_RGGBLevelsMeasured")),
            # The camera's neutral WB presets — the calibration for our tint bias.
            "wb_presets": [lv for lv in
                           (_parse_rggb(rec.get(t)) for t in _WB_PRESET_TAGS) if lv],
        }
    return result


def build_frame(raw_path: Path, rec: dict) -> Frame:
    dt = rec.get("SubSecDateTimeOriginal") or rec.get("DateTimeOriginal")
    frame = Frame(
        raw_path=str(raw_path.resolve()),
        basename=raw_path.stem,
        iso=_to_float(rec.get("ISO")),
        shutter=str(rec.get("ShutterSpeed")) if rec.get("ShutterSpeed") is not None else None,
        aperture=_to_float(rec.get("Aperture")),
        lens=rec.get("LensModel"),
        camera=rec.get("Model"),
        capture_time=str(dt) if dt else None,
        capture_epoch=_parse_epoch(str(dt) if dt else None),
        # ALWAYS 1. `orientation` describes the space the pipeline works in, not the tag on
        # the RAW: previews are stood upright at extraction (see _fast_preview), so the
        # preview — and therefore any crop we measure on it — is already in Lightroom's
        # display space. Passing the RAW's 6/8 through here would make orient_crop rotate
        # the crop a SECOND time and hand Lightroom a sideways frame.
        orientation=1,
        wb=WBAsShot(
            color_temp_as_shot=_to_float(rec.get("ColorTempAsShot")),
            color_temp_measured=_to_float(rec.get("ColorTempMeasured")),
            rggb_levels_as_shot=_parse_rggb(rec.get("WB_RGGBLevelsAsShot")),
        ),
    )
    return frame


# Longest edge of the preview we build. Big enough for reliable face/eye detection,
# small enough to stay fast downstream.
PREVIEW_MAX_PX = int(os.environ.get("CULLEDIT_PREVIEW_PX", "1800"))


def raw_white_balance(raw_path: Path,
                      measured_levels: Optional[List[float]] = None,
                      wb_presets: Optional[List[List[float]]] = None) -> Optional[dict]:
    """(Temperature, Tint) computed from the RAW itself — as-shot, and measured.

    LibRaw hands us both halves of the problem: the neutral the camera shot at
    (`camera_whitebalance`) and the sensor's XYZ matrix (`rgb_xyz_matrix`). Together they
    give the chromaticity of the light, and app/wb/kelvin.py turns that into the same
    Temperature/Tint pair Lightroom shows.

    `measured_levels` (Canon's `WB_RGGBLevelsMeasured`, read separately by exiftool) is
    the camera's own AWB reading of the SCENE. It matters because a photographer on a
    locked manual Kelvin produces an as-shot value that is identical on every frame, so
    it describes their camera setting rather than the light — anchoring to it gives an
    entire wedding one white balance. The measured levels keep tracking the light. Run
    through the same conversion, they yield a per-frame temperature AND tint on Adobe's
    scale (Canon's own Kelvin number is on a different scale and is not comparable).
    """
    try:
        import rawpy
        from ..wb.kelvin import from_rggb_levels, tint_bias
    except ImportError:
        return None
    try:
        import numpy as np
        with rawpy.imread(str(raw_path)) as raw:
            wb = list(raw.camera_whitebalance)
            mat = np.array(raw.rgb_xyz_matrix)[:3, :3]
        if not wb or len(wb) < 3 or wb[1] <= 0:
            return None

        # Calibrate our own tint error against the camera's NEUTRAL WB presets. They carry
        # no green/magenta shift by design, so any tint we compute for them is our bias at
        # that temperature — Sony's read +8..+22, Canon's read ~-2. Interpolating that
        # curve and subtracting it is what removes the magenta cast on Sony bodies without
        # touching Canon. See kelvin.tint_bias.
        bias_pts = []
        for lv in (wb_presets or []):
            pt = from_rggb_levels(lv, mat)
            if pt:
                bias_pts.append(pt)

        def _corrected(levels):
            pt = from_rggb_levels(levels, mat)
            if not pt:
                return None
            temp, tint = pt
            return temp, tint - tint_bias(bias_pts, temp)

        # camera_whitebalance is (R, G1, B, G2); kelvin wants RGGB order.
        g2 = wb[3] if len(wb) > 3 and wb[3] else wb[1]
        out: dict = {}
        tt = _corrected([wb[0], wb[1], g2, wb[2]])
        if tt:
            out["temp_from_raw"] = round(tt[0], 1)
            out["tint_from_raw"] = round(tt[1], 1)
        if measured_levels:
            mm = _corrected(measured_levels)
            if mm:
                out["temp_measured_raw"] = round(mm[0], 1)
                out["tint_measured_raw"] = round(mm[1], 1)
        return out or None
    except Exception as e:
        log.debug("raw WB failed for %s: %s", raw_path.name, e)
        return None


def dng_white_balance(dng_path: str) -> Optional[dict]:
    """(Temperature, Tint) from a DNG's own tags — used for Smart Previews.

    When the RAW originals are offline we edit from Smart Previews, and LibRaw cannot open
    Adobe's lossy DNGs. But the tags we actually need are right there in the file:
    `AsShotNeutral` (the neutral the camera shot at) and `ColorMatrix2` (Adobe's own sensor
    matrix). Run through the same conversion as a RAW, they give white balance to the same
    accuracy — held out against 200 of the photographer's edits, 189 K and tint within 5
    of their choice 89% of the time.

    Without this, an offline edit had NO white-balance anchor and fell back to a flat
    5500 K / tint 0 on every photo — silently overwriting the real WB of the whole shoot.
    """
    if not exiftool_available():
        return None
    try:
        import numpy as np
        from ..wb.kelvin import neutral_to_temp_tint

        out = subprocess.run(
            [EXIFTOOL_BIN, "-j", "-n", "-AsShotNeutral", "-ColorMatrix2", str(dng_path)],
            capture_output=True, text=True, check=False,
        )
        recs = json.loads(out.stdout) if out.stdout else []
        if not recs:
            return None
        r = recs[0]
        neutral = r.get("AsShotNeutral")
        matrix = r.get("ColorMatrix2")
        if not neutral:
            return None
        n = [float(x) for x in str(neutral).split()]
        m = None
        if matrix:
            vals = [float(x) for x in str(matrix).split()]
            if len(vals) >= 9:
                m = np.array(vals[:9]).reshape(3, 3)
        tt = neutral_to_temp_tint(n, m)
        if not tt:
            return None
        return {"temp_from_raw": round(tt[0], 1), "tint_from_raw": round(tt[1], 1)}
    except Exception as e:
        log.debug("DNG WB failed for %s: %s", dng_path, e)
        return None


def _fast_preview(raw_path: Path, dest_dir: Path) -> Optional[Path]:
    """Pull the embedded JPEG via LibRaw and downscale it — ~6.7x faster than exiftool.

    exiftool reads the ENTIRE RAW (24 MB) to fetch any embedded image — measured at
    ~550 ms/file on this drive, which is simply the file's read time. LibRaw seeks
    straight to the thumbnail (~60 ms/file). PIL's draft() then decodes the JPEG at a
    reduced scale in the DCT domain, so the downsize is nearly free.
    """
    try:
        import rawpy
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        with rawpy.imread(str(raw_path)) as raw:
            thumb = raw.extract_thumb()
        if thumb.format != rawpy.ThumbFormat.JPEG:
            return None
        im = Image.open(io.BytesIO(thumb.data))
        im.draft("RGB", (PREVIEW_MAX_PX, PREVIEW_MAX_PX))
        im.thumbnail((PREVIEW_MAX_PX, PREVIEW_MAX_PX), Image.BILINEAR)
        # Stand the preview UP. The embedded JPEG comes out of the RAW in sensor
        # orientation, so a photo shot vertically arrives lying on its side — and every
        # face model we have is trained on upright faces. Measured across 25 vertical
        # photos: 7 faces found sideways, 27 found upright. That silently crippled face
        # detection for straightening, for blink detection in culling, and for the
        # face protection in highlight recovery — on roughly half a wedding.
        #
        # Everything downstream reads preview_path, so fixing it here fixes all of them,
        # and it also puts the preview in the SAME space Lightroom crops in (see
        # frame_from_record, which now reports orientation=1).
        im = ImageOps.exif_transpose(im)
        out = dest_dir / f"{raw_path.stem}.jpg"
        im.convert("RGB").save(out, "JPEG", quality=88)
        return out if out.exists() and out.stat().st_size > 1024 else None
    except Exception as e:  # unsupported RAW, corrupt file, no embedded JPEG…
        log.debug("fast preview failed for %s: %s", raw_path.name, e)
        return None


def extract_previews_batch(raw_paths: List[Path], dest_dir: Path) -> dict:
    """Embedded preview per RAW. Returns {basename_stem: Path}.

    LibRaw first (it seeks to the thumbnail instead of reading the whole file), with
    exiftool as the fallback for anything it can't handle.
    """
    if not raw_paths:
        return {}
    dest_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    remaining: List[Path] = []
    for p in raw_paths:
        out = _fast_preview(p, dest_dir)
        if out:
            result[p.stem] = out
        else:
            remaining.append(p)

    if not remaining or not exiftool_available():
        return result
    for tag in ("-PreviewImage", "-JpgFromRaw", "-ThumbnailImage"):
        if not remaining:
            break
        cmd = [EXIFTOOL_BIN, "-b", tag, "-w!", f"{dest_dir}/%f.jpg",
               "-q", "-q"] + [str(p) for p in remaining]
        try:
            subprocess.run(cmd, capture_output=True, check=False, text=True)
        except Exception as e:
            log.error("batch preview extract failed: %s", e)
            break
        still = []
        for p in remaining:
            out = dest_dir / f"{p.stem}.jpg"
            if out.exists() and out.stat().st_size > 1024:
                _stand_upright(out)      # exiftool hands back the sensor-orientation JPEG
                result[p.stem] = out
            else:
                out.unlink(missing_ok=True)
                still.append(p)
        remaining = still
    return result


def _stand_upright(jpg: Path) -> None:
    """Rotate an extracted preview to display orientation, in place.

    See the note in _fast_preview: sideways previews cost us 3 out of every 4 faces on
    vertically-shot photos.
    """
    try:
        from PIL import Image, ImageOps
        with Image.open(jpg) as im:
            fixed = ImageOps.exif_transpose(im)
            if fixed.size == im.size:
                return                   # already upright
            fixed.convert("RGB").save(jpg, "JPEG", quality=88)
    except Exception as e:
        log.debug("could not stand %s upright: %s", jpg.name, e)


def extract_preview(raw_path: Path, dest_dir: Path) -> Optional[Path]:
    """Extract the largest embedded JPEG preview to dest_dir. Returns its path.

    Tries PreviewImage, then JpgFromRaw, then a thumbnail. Never decodes RAW.
    """
    if not exiftool_available():
        return None
    dest = dest_dir / f"{raw_path.stem}.jpg"
    for tag in ("-PreviewImage", "-JpgFromRaw", "-ThumbnailImage"):
        try:
            with open(dest, "wb") as fh:
                r = subprocess.run(
                    [EXIFTOOL_BIN, "-b", tag, str(raw_path)],
                    stdout=fh, stderr=subprocess.DEVNULL, check=False,
                )
            if dest.exists() and dest.stat().st_size > 1024:
                return dest
        except Exception:
            continue
    if dest.exists() and dest.stat().st_size <= 1024:
        dest.unlink(missing_ok=True)
    return None

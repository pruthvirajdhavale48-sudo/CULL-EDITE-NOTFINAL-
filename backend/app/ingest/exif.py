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
    # The manufacturer, for the camera WB calibration (app/wb/camera_calibration.py).
    "-Make",
    "-ColorTempAsShot",
    "-ColorTempMeasured",
    "-WB_RGGBLevelsAsShot",
    # The camera's own AWB reading of the scene. Recorded even when the photographer
    # locks a manual Kelvin — which is the only case where it matters, because then the
    # as-shot value is a constant that says nothing about the light.
    "-WB_RGGBLevelsMeasured",
] + [
    # The camera's NEUTRAL WB presets — the calibration that cancels our temperature and
    # tint error (app/wb/camera_calibration.py, kelvin.tint_bias). Every manufacturer
    # writes these under its own tag name AND its own channel order, so all the known
    # spellings are requested and normalised on read:
    #     Canon    WB_RGGBLevels* (RGGB) and WB_GRBGLevels* (GRBG)
    #     Sony     WB_RGBLevels*  (RGB)
    #     Nikon    WB_RBLevels*   (R,B with green implied) and WB_RGGBLevels*
    #     Fujifilm WB_GRGBLevels* / WB_GRBLevels* (green first)
    #     Olympus  WB_RBLevels*
    #     Pentax   WB_RGGBLevels*
    #     Sigma    WB_RGBLevels*
    # Asking for a tag a body does not write costs nothing, so this list is a superset.
    f"-WB_{ch}Levels{preset}"
    for ch in ("RGGB", "RGB", "GRBG", "GRGB", "GRB", "RB")
    for preset in ("Tungsten", "Incandescent", "Daylight", "Cloudy", "Shade", "Flash")
]

# Names of the preset tags, in the order above.
_WB_PRESET_CHANNELS = ("RGGB", "RGB", "GRBG", "GRGB", "GRB", "RB")
_WB_PRESET_NAMES = ("Tungsten", "Incandescent", "Daylight", "Cloudy", "Shade", "Flash")
_WB_PRESET_TAGS = [f"WB_{ch}Levels{p}"
                   for ch in _WB_PRESET_CHANNELS for p in _WB_PRESET_NAMES]


def _levels_to_rggb(channels: str, vals: List[float]) -> Optional[List[float]]:
    """Normalise one manufacturer's preset levels into [R, G, G, B].

    The channel order lives in the TAG NAME, not in the values, so a Fujifilm GRGB list
    read as if it were Canon RGGB would silently invert red and green and produce a
    confident, completely wrong calibration. Green-only pairs (Nikon/Olympus `RB`) carry
    red and blue with green implied at unity.
    """
    v = [float(x) for x in vals if x is not None]
    if len(v) < 2:
        return None
    if channels == "RB":                       # R, B (green == 1)
        return [v[0], 1.0, 1.0, v[1]]
    if len(v) < 3:
        return None
    if channels == "RGGB":
        return v[:4] if len(v) >= 4 else [v[0], v[1], v[1], v[2]]
    if channels == "RGB":
        return [v[0], v[1], v[1], v[2]]
    if channels == "GRBG":                     # G, R, B, G
        return [v[1], v[0], v[3] if len(v) >= 4 else v[0], v[2]]
    if channels == "GRGB":                     # G, R, G, B
        return [v[1], v[0], v[2], v[3]] if len(v) >= 4 else [v[1], v[0], v[0], v[2]]
    if channels == "GRB":                      # G, R, B
        return [v[1], v[0], v[0], v[2]]
    return None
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
    # Whether the flash actually fired. Cheap (it is a base EXIF field, no MakerNote
    # parsing), and it is what `scene_classifier._flash_fired` reads: without it that
    # function saw an absent key and returned False for every photo ever taken, so the
    # `flash_dominant` scene could never be classified.
    "-Flash",
    # Preset baseline exposure (from XMP sidecar) — needed for exposure delta calculation
    "-Exposure2012",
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
        from .json_values import finite_json
        return finite_json(float(str(v).split()[0]))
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
            # The same presets keyed by NAME. The temperature calibration needs to know
            # which preset a set of levels belongs to, because that is what gives it a
            # published nominal to compare against; the tint calibration does not, because
            # every preset is neutral regardless of its temperature.
            "wb_presets_named": _named_presets(rec),
            "camera_make": rec.get("Make"),
        }
    return result


def _named_presets(rec: dict) -> Dict[str, List[float]]:
    """{preset name -> [R, G, G, B]} across every manufacturer spelling this file carries.

    Tungsten and Incandescent are the same illuminant under two vendors' names, so they
    collapse to one entry; the first spelling present wins.
    """
    out: Dict[str, List[float]] = {}
    for ch in _WB_PRESET_CHANNELS:
        for name in _WB_PRESET_NAMES:
            vals = _parse_rggb(rec.get(f"WB_{ch}Levels{name}"))
            if not vals:
                continue
            rggb = _levels_to_rggb(ch, vals)
            if not rggb or min(rggb) <= 0:
                continue
            key = "Tungsten" if name == "Incandescent" else name
            out.setdefault(key, rggb)
    return out


def build_frame(raw_path: Path, rec: dict) -> Frame:
    dt = rec.get("SubSecDateTimeOriginal") or rec.get("DateTimeOriginal")
    # Preset baseline exposure (from XMP sidecar Exposure2012) — used as the starting
    # point for exposure delta calculation: final = starting + predicted_delta
    starting_exposure = _to_float(rec.get("Exposure2012"))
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
        # Raw EXIF Flash value, passed through verbatim. exiftool -n yields the numeric
        # bitmask (bit 0 = fired) and without -n a string like "Off, Did not fire";
        # `_flash_fired` already handles bool / int / string, so no normalising here.
        flash=rec.get("Flash"),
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
        starting_exposure=starting_exposure,
    )
    return frame


# Longest edge of the preview we build. Big enough for reliable face/eye detection,
# small enough to stay fast downstream.
PREVIEW_MAX_PX = int(os.environ.get("CULLEDIT_PREVIEW_PX", "1800"))


def raw_white_balance(raw_path: Path,
                      measured_levels: Optional[List[float]] = None,
                      wb_presets: Optional[List[List[float]]] = None,
                      named_presets: Optional[dict] = None,
                      camera_make: Optional[str] = None,
                      camera_model: Optional[str] = None) -> Optional[dict]:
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
        from ..wb.camera_calibration import camera_wb_calibration
        from ..wb.kelvin import from_rggb_levels, tint_bias
    except ImportError:
        return None
    try:
        import numpy as np
        try:
            with rawpy.imread(str(raw_path)) as raw:
                wb = list(raw.camera_whitebalance)
                mat = np.array(raw.rgb_xyz_matrix)[:3, :3]
        except Exception as exc:                     # noqa: BLE001 — LibRaw cannot open this file
            return _wb_from_dng_tags(raw_path, exc)
        if not wb or len(wb) < 3 or wb[1] <= 0:
            return _wb_from_dng_tags(raw_path, "LibRaw reported no camera white balance")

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

        # Hard-coded camera calibration is DISABLED (2026-09): the trained WB model is the
        # authority and learns each body's temperature/tint behaviour from the training data.
        # We anchor on the RAW's own neutral, byte-identical to the Smart-Preview anchor the
        # model was trained against (preview_decode.as_shot_temp_tint), so there is no
        # camera-calibration layer fighting the learned prediction. Re-enable the old
        # calibration with CULLEDIT_WB_CAMERA_CALIBRATION=1.
        _CAM_CAL_ON = os.environ.get("CULLEDIT_WB_CAMERA_CALIBRATION") == "1"
        cal = camera_wb_calibration(camera_make, camera_model, named_presets, mat) \
            if _CAM_CAL_ON else None

        def _corrected(levels):
            from ..wb.kelvin import neutral_has_illuminant, temp_tint_trustworthy
            # The camera multipliers are a neutral: near-equal values mean the file is already
            # white-balanced and carries no reading (kelvin.neutral_has_illuminant).
            try:
                lv = [float(x) for x in list(levels)[:4]]
                neutral = [lv[1] / lv[0], 1.0, lv[1] / lv[2]] if lv[0] and lv[2] else None
            except (TypeError, ValueError, IndexError, ZeroDivisionError):
                neutral = None
            if neutral is not None and not neutral_has_illuminant(neutral):
                return None
            pt = from_rggb_levels(levels, mat)
            if not pt:
                return None
            temp, tint = pt
            if not temp_tint_trustworthy(temp, tint):
                return None
            if _CAM_CAL_ON and cal is not None:
                # Temperature is corrected by the camera calibration (camera_calibration.py).
                # For TINT, subtract only a CONSERVATIVE fraction of the preset bias. Sony's
                # preset bias reads +8..+22, but the photographic evidence shows Sony bodies
                # already land correctly — subtracting the FULL bias overshoots past neutral
                # into GREEN, which is exactly the reported "Sony photos are green" symptom.
                # Scaling the bias down keeps our conversion's systematic magenta error in
                # check without driving the as-shot tint negative.
                tint_bias_strength = 0.45
                return cal.correct(temp), tint - tint_bias(bias_pts, temp) * tint_bias_strength
            # Default: the RAW's own neutral, unmodified — the as-shot anchor the trained
            # model's deltas are added to (final = as_shot + trained_delta).
            return temp, tint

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


def _wb_from_dng_tags(path: Path, why) -> Optional[dict]:
    """The DNG's own AsShotNeutral + ColorMatrix, when LibRaw cannot open the file.

    LibRaw refuses Adobe's LOSSY DNGs — which is what a Smart Preview is — and on the newer
    bodies that is every file: measured over 34 camera bodies in the photographer's catalogs,
    LibRaw read nothing for 80/80 sampled Smart Previews on the Sony ILCE-7M4, ILCE-7RM5,
    ILCE-7RM3A, ILCE-7CM2, ILCE-7RM4, ILME-FX3, Canon EOS R6 Mark II, EOS 5D Mark III/IV, and
    most of them on the R5, R6, Nikon D850 and Z 6_2 — so an edit made from Smart Previews had
    no white-balance anchor at all for those cameras.

    The tags give the SAME number: on every body where both could be read, the two paths agreed
    to 0 K and 0 tint (nothing differed by more than 300 K). This is also exactly what training
    anchored on (preview_decode.as_shot_temp_tint), so inference and training stay identical.
    """
    from .preview_decode import as_shot_temp_tint
    tt = as_shot_temp_tint(str(path))                # fast path: tags read directly, no subprocess
    if tt is None:
        got = dng_white_balance(str(path))           # slower path: exiftool
        if got:
            log.debug("WB for %s came from DNG tags via exiftool (%s)", path.name, why)
        return got
    log.debug("WB for %s came from DNG tags (%s)", path.name, why)
    return {"temp_from_raw": round(tt[0], 1), "tint_from_raw": round(tt[1], 1)}


def dng_white_balance(dng_path: str) -> Optional[dict]:
    """Use the same calibrated DNG anchor for import and model training."""
    from .preview_decode import as_shot_temp_tint
    tt = as_shot_temp_tint(str(dng_path))
    return {"temp_from_raw": round(tt[0], 1), "tint_from_raw": round(tt[1], 1)} if tt else None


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

"""Read a Smart Preview DNG's own data plane directly, instead of through `sips`.

WHAT THIS IS, PRECISELY — because the DNG tag is misleading. Adobe's lossy Smart Preview
declares `PhotometricInterpretation = Linear Raw`, which means only "3 channels, already
demosaiced" — it does NOT mean scene-linear. MEASURED against the `sips` render of the
same file (rms over ~4.4k sampled pixels):

    rms(plane, sips)            0.104   <- closest
    rms(plane, sips ** 2.2)     0.144
    rms(plane ** (1/2.2), sips) 0.216

so the stored plane is tone-encoded, in roughly the same space `sips` outputs. And its
gray-world is R/G 1.027, B/G 1.013 while the file's own `AsShotNeutral` is R/G 0.517,
B/G 0.653 — i.e. **the white balance is already baked into these pixels**. Nothing here
recovers a pre-WB signal; that information survives only in the metadata (see
`read_color_meta`). Any "neutral pixel" statistic computed on this plane measures our
RESIDUAL error, not the scene illuminant.

WHY USE IT ANYWAY. Reading the plane skips a whole rendering stage:
  * 16-bit instead of the 8-bit `sips` JPEG — real precision for histograms and ratios,
  * no JPEG re-encode, so no block artefacts in the statistics,
  * one decode instead of decode + tone-map + re-encode + re-read.

Everything degrades gracefully: if `tifffile`/`imagecodecs` is missing or the file is a
shape we don't recognise, every function returns None and callers fall back to the
existing `sips` path unchanged.
"""
from __future__ import annotations

import logging
import subprocess
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.preview_decode")

# Resolved once — a failed import must not be retried per photo across a 7,000-frame shoot.
_TIFFFILE = None
_CHECKED = False


def _tifffile():
    global _TIFFFILE, _CHECKED
    if not _CHECKED:
        _CHECKED = True
        try:
            import tifffile  # noqa: PLC0415
            import imagecodecs  # noqa: F401,PLC0415  — the JPEG XL codec tifffile calls
            _TIFFFILE = tifffile
        except Exception as e:                       # noqa: BLE001 — optional dependency
            log.info("direct DNG decode unavailable (%s); using sips", e)
            _TIFFFILE = None
    return _TIFFFILE


def available() -> bool:
    """True when the direct path can be used at all."""
    return _tifffile() is not None


def read_plane(sp_path: str) -> Optional[np.ndarray]:
    """The Smart Preview's largest 3-channel image plane as uint16 HxWx3, or None.

    The DNG holds a small embedded thumbnail AND the full-size plane; we take the largest
    3-channel series rather than assuming an index, because that ordering is Adobe's to
    change. Returns None on anything unexpected so the caller falls back to `sips`.
    """
    tf = _tifffile()
    if tf is None:
        return None
    try:
        with tf.TiffFile(str(sp_path)) as f:
            best, best_px = None, -1
            for s in f.series:
                shape = tuple(s.shape)
                if len(shape) != 3 or shape[2] != 3:
                    continue
                px = shape[0] * shape[1]
                if px > best_px:
                    best, best_px = s, px
            if best is None:
                return None
            arr = best.asarray()
    except Exception as e:                           # noqa: BLE001 — never fail an import
        log.debug("direct DNG decode failed for %s (%s)", sp_path, e)
        return None
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    if arr.dtype == np.uint8:                        # only the thumbnail is 8-bit
        return arr.astype(np.uint16) * 257
    return arr.astype(np.uint16, copy=False)


def read_rgb01(sp_path: str) -> Optional[np.ndarray]:
    """The plane as float32 HxWx3 in [0,1] — the form the feature code wants."""
    a = read_plane(sp_path)
    if a is None:
        return None
    return (a.astype(np.float32) / 65535.0)


# --- DNG colour metadata (feeds the Step 3 camera encoder) ------------------------
# These are the tags that DO carry illuminant information, unlike the pixels. Read via
# exiftool because it is already a hard dependency of the ingest path.
_COLOR_TAGS = (
    "AsShotNeutral", "ColorMatrix1", "ColorMatrix2",
    "ForwardMatrix1", "ForwardMatrix2",
    "CalibrationIlluminant1", "CalibrationIlluminant2",
    "BlackLevel", "WhiteLevel",
)


def _nums(s: Optional[str]):
    if not s:
        return None
    out = []
    for tok in str(s).replace(",", " ").split():
        try:
            out.append(float(tok))
        except ValueError:
            return None
    return out or None


def read_color_meta(sp_path: str) -> dict:
    """DNG colour metadata as a plain dict. Missing tags are simply absent.

    `AsShotNeutral` is the important one: it is the camera's own reading of the light and,
    because the pixels have already been white-balanced, it is the ONLY place the scene
    illuminant still exists in a Smart Preview.
    """
    try:
        r = subprocess.run(
            ["exiftool", "-s3", "-n", *[f"-{t}" for t in _COLOR_TAGS], str(sp_path)],
            capture_output=True, text=True, timeout=20,
        )
    except Exception as e:                           # noqa: BLE001
        log.debug("colour metadata read failed for %s (%s)", sp_path, e)
        return {}
    if r.returncode != 0:
        return {}
    # exiftool emits one line per REQUESTED tag that exists, in request order.
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if len(lines) != len(_COLOR_TAGS):
        # A tag was absent, so positional mapping is unsafe — re-read with names.
        return _read_color_meta_named(sp_path)
    out = {}
    for tag, line in zip(_COLOR_TAGS, lines):
        v = _nums(line)
        out[tag] = v if v is not None else line
    return out


def _read_color_meta_named(sp_path: str) -> dict:
    """Fallback that asks exiftool for `Tag: value` pairs, so a missing tag can't shift
    every other value by one line."""
    try:
        r = subprocess.run(
            ["exiftool", "-s", "-n", *[f"-{t}" for t in _COLOR_TAGS], str(sp_path)],
            capture_output=True, text=True, timeout=20,
        )
    except Exception:                                # noqa: BLE001
        return {}
    out = {}
    for ln in r.stdout.splitlines():
        if ":" not in ln:
            continue
        k, _, v = ln.partition(":")
        k, v = k.strip(), v.strip()
        if k in _COLOR_TAGS:
            n = _nums(v)
            out[k] = n if n is not None else v
    return out


# Tags read straight from the DNG's IFD. Same values `read_color_meta` gets from exiftool,
# but ~8.5x cheaper (measured 7 ms vs 60 ms) because it is a library call rather than a
# subprocess — which matters when it runs once per photo across a 60,000-frame training set.
_DNG_TAGS = (
    "AsShotNeutral", "ColorMatrix1", "ColorMatrix2",
    "ForwardMatrix1", "ForwardMatrix2",
    "CameraCalibration1", "CameraCalibration2",
    "CalibrationIlluminant1", "CalibrationIlluminant2",
    "BaselineExposure", "BaselineNoise", "BaselineSharpness",
    "BlackLevel", "WhiteLevel",
)


def _rationals(v):
    """TIFF stores these as flat (numerator, denominator) pairs — turn them into floats.
    Scalars and already-float values pass through untouched."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return [float(v)]
    try:
        vals = list(v)
    except TypeError:
        return None
    if not vals:
        return None
    # A flat even-length run of ints is the rational encoding.
    if len(vals) % 2 == 0 and all(isinstance(x, (int, np.integer)) for x in vals):
        out = []
        for num, den in zip(vals[0::2], vals[1::2]):
            out.append(float(num) / float(den) if den else 0.0)
        return out
    try:
        return [float(x) for x in vals]
    except (TypeError, ValueError):
        return None


def read_dng_tags(sp_path: str) -> dict:
    """DNG colour/calibration tags, read fast. Falls back to exiftool if tifffile can't.

    These are the Step-4 inputs — and `AsShotNeutral` in particular is the camera's own
    reading of the light, which on a Smart Preview is the ONLY surviving trace of the
    scene illuminant (the pixels have already been white-balanced).
    """
    tf = _tifffile()
    if tf is not None:
        try:
            with tf.TiffFile(str(sp_path)) as f:
                tags = f.pages[0].tags
                out = {}
                for name in _DNG_TAGS:
                    t = tags.get(name)
                    if t is None:
                        continue
                    v = _rationals(t.value)
                    if v is not None:
                        out[name] = v
                if out:
                    return out
        except Exception as e:                       # noqa: BLE001
            log.debug("tifffile tag read failed for %s (%s)", sp_path, e)
    return read_color_meta(sp_path)


def as_shot_temp_tint(sp_path: str):
    """(temperature, tint) the camera was set to, from the DNG's own neutral — or None.

    This is the ANCHOR the whole WB stack resolves from at inference time. Training used
    to substitute a flat 5,500 K here because the catalog rows carry no as-shot value,
    which silently biased every prediction by (true_anchor - 5500). See the note in
    `admin_train._decode_samples`.

    Same computation as `exif.dng_white_balance` (AsShotNeutral + ColorMatrix2 through
    `kelvin.neutral_to_temp_tint`) — this is the fast path, reading both tags from the
    already-open DNG instead of spawning exiftool, and it is asserted to agree with that
    function by `tests/test_preview_decode.py`.

    THE MATRIX IS NOT OPTIONAL. Passing `None` makes kelvin fall back to sRGB primaries,
    and MEASURED on kishor 3 that put the tint anchor at a near-constant +114.6 when the
    real one is +12.4 — a ~100-unit error that would poison every tint target.
    """
    tags = read_dng_tags(sp_path)
    ratios = tags.get("AsShotNeutral")
    if not ratios or len(ratios) < 3:
        return None
    matrix = None
    cm = tags.get("ColorMatrix2") or tags.get("ColorMatrix1")
    if cm and len(cm) >= 9:
        matrix = np.asarray([float(x) for x in cm[:9]], dtype=np.float64).reshape(3, 3)
    try:
        from ..wb import kelvin
        tt = kelvin.neutral_to_temp_tint([float(x) for x in ratios[:3]], matrix)
    except Exception as e:                           # noqa: BLE001
        log.debug("neutral->temp/tint failed for %s (%s)", sp_path, e)
        return None
    if not tt:
        return None
    temp, tint = tt
    if not temp or not (1500.0 <= float(temp) <= 20000.0):
        return None
    return (float(temp), float(tint) if tint is not None else 0.0)


def as_shot_neutral_ratios(meta: dict):
    """(R/G, B/G) from AsShotNeutral, or None.

    This is the camera neutral the whole WB anchor is derived from — see wb/kelvin.py,
    which turns it into (CCT, tint). Exposed here so feature code can use the same
    numbers without re-reading the file.
    """
    v = meta.get("AsShotNeutral")
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        return None
    r, g, b = float(v[0]), float(v[1]), float(v[2])
    if g <= 0:
        return None
    return (r / g, b / g)

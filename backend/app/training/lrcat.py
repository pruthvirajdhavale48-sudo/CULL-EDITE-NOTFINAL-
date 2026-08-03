"""Lightroom Classic catalog reader — READ ONLY.

HARD CONSTRAINT: never write to `.lrcat`. Direct catalog writes are fragile and
forbidden. We open the SQLite file in immutable/read-only mode and only SELECT.

We extract, per developed image:
  - develop settings we train on: Temperature, Tint, Exposure, and the crop rect
  - the as-shot camera WB (for the delta target) when present
  - a shoot/cluster key (folder + capture day) for leakage-safe splitting
  - a link to the Smart Preview (by global id / file basename)

Lightroom's schema varies across versions; this reader is defensive and returns
whatever it can, skipping rows it cannot interpret.
"""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

log = logging.getLogger("cullandedit.lrcat")


@dataclass
class CatalogRecord:
    global_id: int
    basename: str                     # image file stem (matches Smart Preview)
    folder_key: str                   # shoot/cluster key for splitting
    capture_day: Optional[str]
    # develop settings (targets)
    temperature: Optional[float]      # Adobe 'Temperature' (Kelvin)
    tint: Optional[float]
    exposure: Optional[float]         # EV
    crop: Optional[dict]              # {top,left,bottom,right,angle}
    develop: dict = None              # ALL parsed crs sliders, keyed by internal name
    # as-shot anchor (for delta target); may be None -> filled from EXIF later
    as_shot_temp: Optional[float] = None
    # --- camera metadata (feature schema v2). Read from the catalog's own harvested EXIF
    # so training and inference agree: exiftool reports the same Model/LensModel strings.
    camera: Optional[str] = None
    lens: Optional[str] = None
    iso: Optional[float] = None
    aperture: Optional[float] = None
    shutter: Optional[float] = None
    focal: Optional[float] = None
    as_shot_tint: Optional[float] = None


def _connect_readonly(lrcat: Path) -> sqlite3.Connection:
    # immutable=1 guarantees no writes and tolerates a catalog open in LrC.
    uri = f"file:{lrcat.as_posix()}?immutable=1&mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    r = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return r is not None


# Develop settings live as a Lua-ish text blob in Adobe_imageDevelopSettings.text.
# We parse the handful of scalar keys we need with tolerant regexes rather than a
# full Lua parser.
import re

from .develop_params import PARAMS

# EVERY key here needs \b, and the reason is not cosmetic. Lightroom's develop settings
# also carry the LOCAL-adjustment versions of these sliders — LocalTemperature, LocalTint,
# LocalExposure2012 — and they sort BEFORE the real ones in the Lua table. Without a word
# boundary, `re.search("Temperature")` finds `LocalTemperature` first and returns ITS
# value, which is 0 on any photo with no local adjustment.
#
# That is exactly what shipped: measured over 8,000 of the photographer's own hand-edited
# photos, the temperature regex returned **0 on 99.7%** of them (20 distinct values,
# median 0). With \b it returns 3,011 distinct values, median 4610 K, range 2000-50000.
# **The white-balance model was trained on Temperature = 0 for every example** — which is
# why its predictions were worthless and MODEL_WEIGHT had to be set to 0 to stop it
# making WB worse. `tint` already had \b, which is why tint learned and temperature did
# not. `_PARAM_RE` below builds every other parameter WITH \b; only these three were
# hand-written, and only these three were exposed.
_KEYS = {
    "temperature": re.compile(r'\bTemperature\s*=\s*(-?\d+(?:\.\d+)?)'),
    "tint": re.compile(r'\bTint\s*=\s*(-?\d+(?:\.\d+)?)'),
    "exposure": re.compile(r'\bExposure2012\s*=\s*(-?\d+(?:\.\d+)?)'),
}

# Regex per develop parameter, matched against the develop-settings text blob.
_PARAM_RE = {p.name: re.compile(rf'\b{re.escape(p.crs)}\s*=\s*(-?\d+(?:\.\d+)?)') for p in PARAMS}
_CROP = {
    "top": re.compile(r'CropTop\s*=\s*(-?\d+(?:\.\d+)?)'),
    "left": re.compile(r'CropLeft\s*=\s*(-?\d+(?:\.\d+)?)'),
    "bottom": re.compile(r'CropBottom\s*=\s*(-?\d+(?:\.\d+)?)'),
    "right": re.compile(r'CropRight\s*=\s*(-?\d+(?:\.\d+)?)'),
    "angle": re.compile(r'CropAngle\s*=\s*(-?\d+(?:\.\d+)?)'),
    "used": re.compile(r'HasCrop\s*=\s*true'),
}


def _parse_develop_text(text: str) -> dict:
    out: dict = {}
    if not text:
        return out
    for key, rx in _KEYS.items():
        m = rx.search(text)
        if m:
            out[key] = float(m.group(1))
    # ALL develop sliders, keyed by internal name (temp/tint kept absolute here).
    develop: dict = {}
    for name, rx in _PARAM_RE.items():
        m = rx.search(text)
        if m:
            develop[name] = float(m.group(1))
    out["develop"] = develop
    if _CROP["used"].search(text):
        crop = {}
        for k in ("top", "left", "bottom", "right", "angle"):
            m = _CROP[k].search(text)
            crop[k] = float(m.group(1)) if m else (0.0 if k == "angle" else None)
        out["crop"] = crop
    return out


def read_catalog(lrcat_path: str, limit: Optional[int] = None) -> List[CatalogRecord]:
    """Read develop records from a .lrcat. Returns [] if schema is unrecognized."""
    p = Path(lrcat_path)
    if not p.is_file():
        log.warning("catalog not found: %s", p)
        return []
    con = _connect_readonly(p)
    try:
        if not _table_exists(con, "Adobe_imageDevelopSettings"):
            log.warning("catalog %s: no Adobe_imageDevelopSettings table", p.name)
            return []
        # The camera/lens join is OPTIONAL. Lightroom's schema varies across versions and
        # a minimal catalog may not carry the harvested-EXIF tables at all; a hard join
        # would make read_catalog return NOTHING there and silently break training on
        # exactly the catalogs that need the most tolerance. Camera metadata is a bonus
        # (feature schema v2), never a precondition for reading develop settings.
        has_exif = (_table_exists(con, "AgHarvestedExifMetadata")
                    and _table_exists(con, "AgInternedExifCameraModel"))
        has_lens = has_exif and _table_exists(con, "AgInternedExifLens")
        cam_cols = ("""
               cam.value         AS camera,
               hem.isoSpeedRating AS iso,
               hem.aperture      AS aperture,
               hem.shutterSpeed  AS shutter,
               hem.focalLength   AS focal,""" if has_exif else "")
        lens_col = "\n               lens.value        AS lens," if has_lens else ""
        cam_join = ("""
        LEFT JOIN AgHarvestedExifMetadata hem      ON hem.image = aimg.id_local
        LEFT JOIN AgInternedExifCameraModel cam    ON cam.id_local = hem.cameraModelRef""" if has_exif else "")
        lens_join = ("\n        LEFT JOIN AgInternedExifLens lens           ON lens.id_local = hem.lensRef"
                     if has_lens else "")
        # Join develop settings -> image -> file -> folder for a shoot key.
        sql = f"""
        SELECT ai.id_global      AS gid,
               afile.baseName    AS basename,
               afolder.pathFromRoot AS folder,
               aimg.captureTime  AS capture,{cam_cols}{lens_col}
               ids.text          AS devtext
        FROM   Adobe_imageDevelopSettings ids
        JOIN   Adobe_images aimg           ON aimg.id_local = ids.image
        JOIN   AgLibraryFile afile         ON afile.id_local = aimg.rootFile
        LEFT JOIN AgLibraryFolder afolder  ON afolder.id_local = afile.folder
        LEFT JOIN Adobe_images ai          ON ai.id_local = aimg.id_local{cam_join}{lens_join}
        """
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = con.execute(sql).fetchall()
    except sqlite3.Error as e:
        log.error("catalog read failed (%s): %s", p.name, e)
        return []
    finally:
        con.close()

    records: List[CatalogRecord] = []
    for r in rows:
        parsed = _parse_develop_text(r["devtext"] or "")
        capture = r["capture"]
        day = str(capture)[:10] if capture else None
        folder = (r["folder"] or "").strip("/") or "root"
        records.append(CatalogRecord(
            global_id=r["gid"] if isinstance(r["gid"], int) else 0,
            basename=(r["basename"] or "").strip(),
            folder_key=folder,
            capture_day=day,
            camera=(r["camera"] or None) if "camera" in r.keys() else None,
            lens=(r["lens"] or None) if "lens" in r.keys() else None,
            iso=_num(r["iso"]) if "iso" in r.keys() else None,
            aperture=_num(r["aperture"]) if "aperture" in r.keys() else None,
            shutter=_num(r["shutter"]) if "shutter" in r.keys() else None,
            focal=_num(r["focal"]) if "focal" in r.keys() else None,
            temperature=parsed.get("temperature"),
            tint=parsed.get("tint"),
            exposure=parsed.get("exposure"),
            crop=parsed.get("crop"),
            develop=parsed.get("develop", {}),
        ))
    log.info("Read %d develop records from %s", len(records), p.name)
    return records


def _num(v):
    """Catalog EXIF columns are REAL but occasionally NULL/garbage."""
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None

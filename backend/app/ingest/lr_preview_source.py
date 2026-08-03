"""Lightroom's own rendered previews as a pixel source — the last resort.

Order of preference for getting pixels out of a catalog:

    1. the RAW original            best, but it lives on a drive that is often unplugged
    2. the Smart Preview           a lossy DNG; needs the photographer to have built them
    3. THIS: `<Catalog> Previews.lrdata`   Lightroom renders these for every photo it has
                                           ever displayed, without anyone asking it to

The third one matters because the second is optional. A photographer who never ticked
"Build Smart Previews" has no Smart Previews, and if their drive is unplugged the app used
to simply refuse the shoot — even though Lightroom was cheerfully showing them the very
same photos from a preview cache sitting right next to the catalog.

Layout (Lightroom Classic): sharded `<u0>/<u0:4>/<uuid>-<hash>_<size>`, where `uuid` is
`AgLibraryFile.id_global` (the same key Smart Previews use) and `<size>` is the long edge
(256 / 320 / 1024 / 2048…). Despite the extension-less names the files are plain JPEGs, so
the biggest one for a photo can be used directly.

The catch, and the reason this is third and not first: these are RENDERED previews. They
already have the photographer's develop settings baked in, and they are capped at ~1024px.
Good enough to find a blown window or a tilted horizon; NOT the untouched sensor data. So
white balance, which must come from the RAW's own neutral, is left alone when this is the
source — see app/wb/kelvin.py.
"""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("cullandedit.lr_preview")

# "<uuid>-<hash>_<longedge>"
_NAME_RE = re.compile(r"^(?P<uuid>[0-9A-Fa-f-]{36})-[0-9a-f]+_(?P<size>\d+)$")
# Anything smaller is a thumbnail — too small to detect a face or a blown region in.
MIN_USEFUL_PX = 512


def previews_dir(lrcat: Path) -> Optional[Path]:
    """`<catalog> Previews.lrdata` next to the .lrcat, if present."""
    d = lrcat.parent / f"{lrcat.stem} Previews.lrdata"
    return d if d.is_dir() else None


def _index(lrdata: Path) -> Dict[str, Tuple[int, Path]]:
    """{uuid: (longest_edge, path)} — the BIGGEST rendered preview per photo.

    Lightroom keeps several sizes per photo (a 256 thumbnail, a 1024 fit preview…). We
    want the largest, so the scan keeps a running max rather than the first hit.
    """
    best: Dict[str, Tuple[int, Path]] = {}
    for p in lrdata.rglob("*"):
        if not p.is_file():
            continue
        m = _NAME_RE.match(p.name)
        if not m:
            continue
        size = int(m.group("size"))
        if size < MIN_USEFUL_PX:
            continue
        uuid = m.group("uuid").upper()
        cur = best.get(uuid)
        if cur is None or size > cur[0]:
            best[uuid] = (size, p)
    return best


def list_folder_previews(lrcat: Path, folder_path: str) -> List[dict]:
    """Photos in `folder_path` that have a rendered Lightroom preview on disk."""
    lrdata = previews_dir(lrcat)
    if not lrdata:
        return []

    target = folder_path.rstrip("/")
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    except sqlite3.Error:
        return []
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT lf.baseName AS base, lf.extension AS ext, lf.id_global AS uuid
            FROM AgLibraryFile lf
            JOIN AgLibraryFolder fol ON fol.id_local = lf.folder
            LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fol.rootFolder
            WHERE (COALESCE(rf.absolutePath,'')||COALESCE(fol.pathFromRoot,'')) IN (?, ?)
            """,
            (target, target + "/"),
        ).fetchall()
    except sqlite3.Error as e:
        log.warning("preview folder query failed: %s", e)
        return []
    finally:
        con.close()

    if not rows:
        return []

    index = _index(lrdata)
    out: List[dict] = []
    for r in rows:
        uuid = (r["uuid"] or "").upper()
        hit = index.get(uuid)
        if not hit:
            continue
        size, path = hit
        ext = r["ext"] or ""
        out.append({
            "base": r["base"],
            "ext": ext,
            "raw_path": f"{target}/{r['base']}.{ext}" if ext else f"{target}/{r['base']}",
            "preview_path": str(path),
            "px": size,
        })
    return out


def count_folder_previews(lrcat: Path, folder_path: str) -> int:
    return len(list_folder_previews(lrcat, folder_path))


def decode_to_jpeg(src: str, out_path: Path, max_px: int = 2560) -> bool:
    """Copy a rendered preview out as a normal JPEG the pipeline can open.

    They are already JPEGs, so this is a re-save rather than a decode — but going through
    PIL strips Lightroom's container quirks and guarantees the rest of the app gets a file
    it can definitely read.
    """
    try:
        from PIL import Image
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            if max(im.size) > max_px:
                im.thumbnail((max_px, max_px))
            im.save(str(out_path), "JPEG", quality=90)
        return out_path.exists() and out_path.stat().st_size > 0
    except Exception as e:
        log.debug("preview decode failed for %s: %s", src, e)
        return False

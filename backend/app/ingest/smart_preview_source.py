"""Use Lightroom Smart Previews as the pixel source when RAW originals are
offline.

Lightroom stores a lossy DNG per photo inside `<Catalog> Smart Previews.lrdata`,
named by the file's global UUID and sharded `<u0>/<u0:4>/<uuid>.dng`. The catalog
links them via `AgDNGProxyInfo.fileUUID == AgLibraryFile.id_global` (status 'V' =
available). We resolve each photo in a folder to its Smart Preview, decode it to a
JPEG, and hand that to the normal edit pipeline as `preview_path` — every AI stage
(crop/straighten/mask/cull) reads `preview_path`, and the catalog write matches by
basename, so nothing on the offline drive is ever touched.
"""
from __future__ import annotations

import logging
import sqlite3
import subprocess
from pathlib import Path
from typing import List, Optional

log = logging.getLogger("cullandedit.smart_source")


def smart_previews_dir(lrcat: Path) -> Optional[Path]:
    """`<catalog> Smart Previews.lrdata` next to the .lrcat, if present."""
    d = lrcat.parent / f"{lrcat.stem} Smart Previews.lrdata"
    return d if d.is_dir() else None


def _sp_path(lrdata: Path, uuid: str) -> Path:
    return lrdata / uuid[0] / uuid[:4] / f"{uuid}.dng"


def list_folder_previews(lrcat: Path, folder_path: str) -> List[dict]:
    """Photos in `folder_path` (per the catalog) that have a Smart Preview on
    disk. Returns [{base, ext, raw_path, sp_path}] — raw_path is the catalog's
    stored (possibly offline) path, used only for basename matching."""
    lrdata = smart_previews_dir(lrcat)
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
            SELECT lf.baseName AS base, lf.extension AS ext, lf.id_global AS uuid,
                   COALESCE(rf.absolutePath,'')||COALESCE(fol.pathFromRoot,'') AS folder,
                   px.status AS status, ai.captureTime AS capture
            FROM AgLibraryFile lf
            JOIN AgLibraryFolder fol ON fol.id_local = lf.folder
            LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fol.rootFolder
            LEFT JOIN AgDNGProxyInfo px ON px.fileUUID = lf.id_global
            LEFT JOIN Adobe_images ai ON ai.rootFile = lf.id_local
            WHERE (COALESCE(rf.absolutePath,'')||COALESCE(fol.pathFromRoot,'')) IN (?, ?)
            """,
            (target, target + "/"),
        ).fetchall()
    except sqlite3.Error as e:
        log.warning("smart preview folder query failed: %s", e)
        return []
    finally:
        con.close()

    out: List[dict] = []
    for r in rows:
        uuid = r["uuid"]
        if not uuid:
            continue
        sp = _sp_path(lrdata, uuid)
        if not sp.exists():
            continue
        out.append({
            "base": r["base"],
            "ext": r["ext"] or "",
            "raw_path": f"{target}/{r['base']}.{r['ext']}" if r["ext"] else f"{target}/{r['base']}",
            "sp_path": str(sp),
            # Catalog capture time (ISO-8601). The pipeline needs it for burst grouping —
            # frames shot seconds apart are one burst regardless of framing, the only
            # orientation-invariant signal. Without it every catalog cull grouped blind.
            "capture": r["capture"],
        })
    return out


def count_folder_previews(lrcat: Path, folder_path: str) -> int:
    return len(list_folder_previews(lrcat, folder_path))


def decode_to_jpeg(sp_path: str, out_path: Path, max_px: int = 2560) -> bool:
    """Render a Smart Preview DNG to a full-resolution sRGB JPEG for the pipeline.

    Adobe's lossy Smart Preview DNGs aren't decodable by libraw/rawpy, but macOS
    ImageIO (`sips`) handles them natively — and this app is macOS-only. Falls
    back to rawpy, then the embedded 256px thumbnail as a last resort.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Primary: macOS `sips` (ImageIO) → full-res, correct colors.
    try:
        import subprocess
        r = subprocess.run(
            ["sips", "-s", "format", "jpeg", "-Z", str(max_px), str(sp_path),
             "--out", str(out_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
        )
        if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return True
    except Exception as e:
        log.debug("sips decode failed for %s (%s)", sp_path, e)

    # Fallbacks (rarely reached on macOS).
    from PIL import Image
    im = None
    try:
        import rawpy  # type: ignore
        with rawpy.imread(str(sp_path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
        im = Image.fromarray(rgb)
    except Exception:
        try:
            im = Image.open(str(sp_path)).convert("RGB")
        except Exception:
            im = None
    if im is None:
        return False
    try:
        im = im.convert("RGB")
        im.thumbnail((max_px, max_px))
        im.save(str(out_path), "JPEG", quality=90)
        return True
    except Exception as e:
        log.warning("failed writing decoded preview %s: %s", out_path, e)
        return False


# --- fast grid thumbnails ----------------------------------------------------------
# Decoding a Smart Preview properly costs ~156 ms (JPEG XL via sips) and the photographer
# waits ~10 min on a 7,600-photo shoot before seeing anything. But every Smart Preview DNG
# also carries a small embedded JPEG, and exiftool can rip those in BULK: measured
# **18 ms/photo batched** (the 477 ms a single call costs is exiftool's process spawn, not
# the extraction) — 8.7x faster, so the grid fills in ~2 min instead of ~10.
#
# They are only 256px, which is plenty for the grid but NOT for face detection, so these
# are thumbnails ONLY; the full decode still runs behind them for the culling analysis.
THUMB_BATCH = 200


def extract_thumbs_batch(sp_paths, out_dir: Path) -> dict:
    """{smart-preview stem (the DNG's UUID) -> thumb_path} — embedded 256px JPEGs in bulk.

    Keyed by the DNG's own stem because that is what exiftool's `-w %f.jpg` names the
    output; the caller maps sp_path -> photo basename.

    Best-effort: a file exiftool cannot read is simply absent from the result and the
    caller falls back to the full decode for it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    found: dict = {}
    paths = [str(p) for p in sp_paths]
    for i in range(0, len(paths), THUMB_BATCH):
        chunk = paths[i:i + THUMB_BATCH]
        try:
            subprocess.run(
                ["exiftool", "-b", "-PreviewImage", "-w", f"{out_dir}/%f.jpg", "-q", "-q", *chunk],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300,
            )
        except Exception as e:
            log.debug("thumb batch failed (%d files): %s", len(chunk), e)
    for src in paths:
        p = out_dir / f"{Path(src).stem}.jpg"
        if p.is_file() and p.stat().st_size > 0:
            found[p.stem] = p

    # The embedded JPEG comes out in SENSOR orientation with its EXIF tag STRIPPED, so
    # exif_transpose cannot save it and vertical shots showed up lying on their side in the
    # grid. Read the orientation from the source DNGs (one batched call) and bake it in.
    _upright_thumbs(paths, found)
    return found


# EXIF orientation -> the PIL transform that undoes it.
_ORIENT_OPS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM",
               5: "TRANSPOSE", 6: "ROTATE_270", 7: "TRANSVERSE", 8: "ROTATE_90"}


def _upright_thumbs(sp_paths, found: dict) -> None:
    """Rotate extracted thumbs to display orientation, in place. Best-effort."""
    if not found:
        return
    try:
        from PIL import Image
        for i in range(0, len(sp_paths), THUMB_BATCH):
            chunk = sp_paths[i:i + THUMB_BATCH]
            r = subprocess.run(["exiftool", "-Orientation#", "-s3", "-q", "-q", *chunk],
                               capture_output=True, text=True, timeout=300)
            vals = r.stdout.splitlines()
            if len(vals) != len(chunk):
                continue                      # can't align tags to files — leave them be
            for src, val in zip(chunk, vals):
                op = _ORIENT_OPS.get(int(val.strip() or 1) if val.strip().isdigit() else 1)
                thumb = found.get(Path(src).stem)
                if not op or not thumb:
                    continue
                with Image.open(thumb) as im:
                    im.transpose(getattr(Image.Transpose, op)).save(thumb, "JPEG", quality=85)
    except Exception as e:
        log.debug("thumb upright pass skipped: %s", e)

"""Catalog / folder browsing for the Edit workspace.

Two sources:
  - scan_folder_tree(): recursively counts RAW files per subfolder of any folder
    (works with no catalog; fast; testable).
  - read_lrcat_tree(): best-effort folder tree + counts from a Lightroom .lrcat
    (read-only), so a photographer can browse an existing catalog's folders.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .ingest.exif import RAW_EXTS

log = logging.getLogger("cullandedit.catalog")
router = APIRouter(prefix="/catalog", tags=["catalog"])

_IMG_EXTS = RAW_EXTS | {".jpg", ".jpeg", ".tif", ".tiff", ".png"}


def scan_folder_tree(root: Path, max_depth: int = 5) -> dict:
    """Recursively count image files per subfolder. Returns a nested tree node."""
    def walk(d: Path, depth: int) -> dict:
        direct = 0
        children = []
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except (PermissionError, OSError):
            entries = []
        for e in entries:
            try:
                if e.is_file() and e.suffix.lower() in _IMG_EXTS:
                    direct += 1
                elif e.is_dir() and not e.name.startswith(".") and depth < max_depth:
                    child = walk(e, depth + 1)
                    if child["count"] > 0:
                        children.append(child)
            except (PermissionError, OSError):
                continue
        total = direct + sum(c["count"] for c in children)
        return {"name": d.name, "path": str(d), "count": total,
                "direct": direct, "children": children}

    return walk(root, 0)


def read_lrcat_tree(lrcat: Path) -> list:
    """Folder list with photo counts from a .lrcat (read-only). Best effort."""
    uri = f"file:{lrcat.as_posix()}?immutable=1&mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return []
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT COALESCE(rf.absolutePath,'') || COALESCE(f.pathFromRoot,'') AS path,
                   COALESCE(rf.absolutePath,'') AS root,
                   COALESCE(rf.name,'')         AS root_name,
                   COALESCE(f.pathFromRoot,'')  AS rel,
                   COUNT(af.id_local) AS n
            FROM AgLibraryFolder f
            LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = f.rootFolder
            LEFT JOIN AgLibraryFile af ON af.folder = f.id_local
            GROUP BY f.id_local
            HAVING n > 0
            ORDER BY path
            """
        ).fetchall()
    except sqlite3.Error as e:
        log.warning("lrcat tree read failed: %s", e)
        return []
    finally:
        con.close()
    # `root`/`root_name`/`rel` are carried through so the UI can build the tree the way
    # LIGHTROOM does — one top-level entry per AgLibraryRootFolder — instead of guessing
    # where the shoots begin from the absolute path. MEASURED, eternal wedding catalog:
    # its 21 roots span "/Volumes/(pruthvi) Extreme Pro/...", "/Volumes/Work/eternal/..."
    # AND "/Users/.../Pictures/2026/", so there is no common prefix and a path-based
    # walker stops at the mount point, showing one useless "Volumes  86,641" row.
    # The root folders ARE the answer; the catalog states them outright.
    return [{"path": r["path"].rstrip("/"),
             "name": Path(r["path"].rstrip("/")).name or r["path"],
             "root": r["root"].rstrip("/"),
             "rootName": r["root_name"] or Path(r["root"].rstrip("/")).name,
             "rel": r["rel"].strip("/"),
             "count": r["n"]} for r in rows if r["path"]]


def _folder_scope(folders: Optional[list]) -> tuple:
    """(join, where, params) restricting a query to photos inside `folders`.

    Empty/None = the whole catalog. Photo folder paths are stored as
    rootFolder.absolutePath || folder.pathFromRoot (with a trailing '/'), so a
    `<folder>/%` LIKE also picks up sub-folders.
    """
    folders = [f for f in (folders or []) if f and f != "__root__"]
    if not folders:
        return "", "", []
    join = ("JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile "
            "JOIN AgLibraryFolder fo ON fo.id_local = lf.folder "
            "LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fo.rootFolder ")
    ors = " OR ".join(
        ["(COALESCE(rf.absolutePath,'') || COALESCE(fo.pathFromRoot,'')) LIKE ?"] * len(folders))
    return join, f"WHERE ({ors})", [f.rstrip('/') + "/%" for f in folders]


def read_lrcat_filters(lrcat: Path, folders: Optional[list] = None) -> dict:
    """Filter values present in the catalog (star rating, colour label, flag,
    camera, file type) with photo counts — powers the culling Filters panel.

    `folders` scopes the counts to the folders the photographer selected, so the
    panel shows what's actually IN their selection, not the whole catalog.
    """
    out: dict = {"ratings": [], "labels": [], "flags": [], "cameras": [], "formats": []}
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    except sqlite3.Error:
        return out
    j, w, p = _folder_scope(folders)
    try:
        for r, n in con.execute(
                f"SELECT COALESCE(ai.rating,0), COUNT(*) FROM Adobe_images ai {j}{w} "
                "GROUP BY 1 ORDER BY 1", p):
            out["ratings"].append({"value": int(r), "count": n})
        for lbl, n in con.execute(
                f"SELECT COALESCE(NULLIF(ai.colorLabels,''),'None'), COUNT(*) "
                f"FROM Adobe_images ai {j}{w} GROUP BY 1 ORDER BY 1", p):
            out["labels"].append({"value": lbl, "count": n})
        for pk, n in con.execute(
                f"SELECT COALESCE(ai.pick,0), COUNT(*) FROM Adobe_images ai {j}{w} GROUP BY 1", p):
            out["flags"].append({"value": _FLAG_NAME.get(float(pk), "Unflagged"), "count": n})
        for fmt, n in con.execute(
                f"SELECT COALESCE(NULLIF(ai.fileFormat,''),'?'), COUNT(*) "
                f"FROM Adobe_images ai {j}{w} GROUP BY 1 ORDER BY 2 DESC", p):
            out["formats"].append({"value": fmt, "count": n})
        try:
            cam_join = j + ("JOIN AgHarvestedExifMetadata h ON h.image = ai.id_local "
                            "JOIN AgInternedExifCameraModel cm ON cm.id_local = h.cameraModelRef ")
            for cam, n in con.execute(
                    f"SELECT cm.value, COUNT(*) FROM Adobe_images ai {cam_join}{w} "
                    "GROUP BY cm.value ORDER BY 2 DESC", p):
                out["cameras"].append({"value": cam, "count": n})
        except sqlite3.Error:
            pass          # older schema without the interned-camera tables
    except sqlite3.Error as e:
        log.warning("lrcat filters read failed: %s", e)
    finally:
        con.close()
    return out


_FLAG_NAME = {1.0: "Flagged", -1.0: "Rejected", 0.0: "Unflagged"}
_FLAG_VALUE = {v: k for k, v in _FLAG_NAME.items()}


def filtered_basenames(lrcat: Path, folder: str, filters: Optional[dict]) -> Optional[set]:
    """Basenames of photos in `folder` that match `filters`.

    Returns None when no filter is active (caller keeps every photo). Only keys the
    user actually narrowed are applied, so an untouched section never excludes.
    """
    if not filters:
        return None
    ratings = filters.get("ratings")
    labels = filters.get("labels")
    flags = filters.get("flags")
    cameras = filters.get("cameras")
    formats = filters.get("formats")
    if not any([ratings, labels, flags, cameras, formats]):
        return None

    where, params = ["(COALESCE(rf.absolutePath,'') || COALESCE(fo.pathFromRoot,'')) LIKE ?"], \
                    [folder.rstrip("/") + "/%"]
    if ratings:
        where.append("COALESCE(ai.rating,0) IN (%s)" % ",".join("?" * len(ratings)))
        params += [int(r) for r in ratings]
    if labels:
        where.append("COALESCE(NULLIF(ai.colorLabels,''),'None') IN (%s)" % ",".join("?" * len(labels)))
        params += list(labels)
    if flags:
        where.append("COALESCE(ai.pick,0) IN (%s)" % ",".join("?" * len(flags)))
        params += [_FLAG_VALUE.get(f, 0.0) for f in flags]
    if formats:
        where.append("COALESCE(ai.fileFormat,'') IN (%s)" % ",".join("?" * len(formats)))
        params += list(formats)

    join_cam = ""
    if cameras:
        join_cam = ("JOIN AgHarvestedExifMetadata h ON h.image = ai.id_local "
                    "JOIN AgInternedExifCameraModel cm ON cm.id_local = h.cameraModelRef ")
        where.append("cm.value IN (%s)" % ",".join("?" * len(cameras)))
        params += list(cameras)

    sql = (
        "SELECT lf.baseName FROM Adobe_images ai "
        "JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile "
        "JOIN AgLibraryFolder fo ON fo.id_local = lf.folder "
        "LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fo.rootFolder "
        f"{join_cam}WHERE " + " AND ".join(where)
    )
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        return {r[0] for r in con.execute(sql, params)}
    except sqlite3.Error as e:
        log.warning("lrcat filter query failed: %s", e)
        return None
    finally:
        con.close()


class TreeBody(BaseModel):
    path: str


@router.post("/scan")
def api_scan(body: TreeBody):
    root = Path(body.path)
    if not root.is_dir():
        raise HTTPException(400, "not a folder")
    return scan_folder_tree(root)


@router.post("/lrcat")
def api_lrcat(body: TreeBody):
    p = Path(body.path)
    if not p.is_file():
        raise HTTPException(400, "not a .lrcat file")
    return {"catalog": p.name, "folders": read_lrcat_tree(p)}


class FiltersBody(BaseModel):
    path: str
    # Selected folders — scope the counts to what the photographer picked.
    folders: Optional[list] = None


@router.post("/filters")
def api_filters(body: FiltersBody):
    """Star ratings / colour labels / flags / cameras / file types present in a
    catalog (or just the selected folders), with counts — powers the Filters panel."""
    p = Path(body.path)
    if not p.is_file():
        raise HTTPException(400, "not a .lrcat file")
    return read_lrcat_filters(p, body.folders)


def count_filtered(lrcat: Path, folders: Optional[list], filters: Optional[dict]) -> int:
    """How many photos in `folders` match `filters`. Counts rows, so basenames that
    repeat across folders are not merged away."""
    join, where_sql, params = _folder_scope(folders)
    clauses = [where_sql[6:]] if where_sql else []      # strip the leading "WHERE "
    params = list(params)
    f = filters or {}

    if f.get("ratings"):
        clauses.append("COALESCE(ai.rating,0) IN (%s)" % ",".join("?" * len(f["ratings"])))
        params += [int(r) for r in f["ratings"]]
    if f.get("labels"):
        clauses.append("COALESCE(NULLIF(ai.colorLabels,''),'None') IN (%s)"
                       % ",".join("?" * len(f["labels"])))
        params += list(f["labels"])
    if f.get("flags"):
        clauses.append("COALESCE(ai.pick,0) IN (%s)" % ",".join("?" * len(f["flags"])))
        params += [_FLAG_VALUE.get(x, 0.0) for x in f["flags"]]
    if f.get("formats"):
        clauses.append("COALESCE(ai.fileFormat,'') IN (%s)" % ",".join("?" * len(f["formats"])))
        params += list(f["formats"])
    if f.get("cameras"):
        join += ("JOIN AgHarvestedExifMetadata h ON h.image = ai.id_local "
                 "JOIN AgInternedExifCameraModel cm ON cm.id_local = h.cameraModelRef ")
        clauses.append("cm.value IN (%s)" % ",".join("?" * len(f["cameras"])))
        params += list(f["cameras"])

    sql = f"SELECT COUNT(*) FROM Adobe_images ai {join}"
    if clauses:
        sql += "WHERE " + " AND ".join(clauses)
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    except sqlite3.Error:
        return 0
    try:
        return int(con.execute(sql, params).fetchone()[0])
    except sqlite3.Error as e:
        log.warning("filter count failed: %s", e)
        return 0
    finally:
        con.close()


class FilterCountBody(BaseModel):
    catalog_path: str
    folders: Optional[list] = None
    filters: Optional[dict] = None


@router.post("/filter-count")
def api_filter_count(body: FilterCountBody):
    """How many photos in the selected folders survive the chosen filters — shown
    live in the Filters panel so the photographer knows what Apply will select."""
    lrcat = Path(body.catalog_path)
    if not lrcat.is_file():
        raise HTTPException(400, "not a .lrcat file")
    return {"count": count_filtered(lrcat, body.folders, body.filters)}


class SmartScanBody(BaseModel):
    catalog_path: str
    folder: str


@router.post("/smart-scan")
def api_smart_scan(body: SmartScanBody):
    """How many photos in `folder` we can edit with the originals offline.

    Counts BOTH pixel sources the catalog can offer — Smart Previews, and Lightroom's own
    rendered previews — because either is enough to run the edit. Reporting only the first
    is what made the app refuse shoots it was perfectly capable of editing.
    """
    from .ingest import lr_preview_source
    from .ingest.smart_preview_source import count_folder_previews, smart_previews_dir

    lrcat = Path(body.catalog_path)
    if not lrcat.is_file():
        return {"count": 0, "has_lrdata": False, "source": None}

    smart = count_folder_previews(lrcat, body.folder)
    if smart:
        return {"count": smart, "has_lrdata": True, "source": "smart_preview"}

    rendered = lr_preview_source.count_folder_previews(lrcat, body.folder)
    return {"count": rendered,
            "has_lrdata": smart_previews_dir(lrcat) is not None,
            "source": "lr_preview" if rendered else None}

"""The folder tree must be rooted on the CATALOG's roots, not on the filesystem.

REGRESSION. The eternal wedding catalog keeps its 21 root folders on three different
mounts — "/Volumes/(pruthvi) Extreme Pro/…", "/Volumes/Work/eternal/…" and
"/Users/…/Pictures/2026/". The UI used to infer where the shoots began by walking down
the absolute paths through single-child links, which works only when every root shares
one prefix. With no common prefix the walk halted at the mount point and the panel
showed a single useless row, "Volumes  86,641", instead of the shoots.

Lightroom already records the answer in AgLibraryRootFolder, so `read_lrcat_tree` hands
`root` / `rootName` / `rel` to the UI and nothing has to be inferred. These tests pin
that contract: the keys are present, `rootName` is Lightroom's own display name, and
`rel` is relative to the root (never the absolute path).
"""
import sqlite3
from pathlib import Path

from app.catalog import read_lrcat_tree

# Two roots on different mounts — the exact shape that defeated the path walk.
ROOTS = [
    (1, "/Volumes/Extreme Pro/eternal wedding/high effort work/", "high effort work"),
    (2, "/Users/x/Pictures/2026/", "2026"),
]
FOLDERS = [
    (10, 1, ""),            # the root folder itself
    (11, 1, "Photo/"),
    (12, 1, "Photo/R5/"),
    (20, 2, "2026-03-16/"),
]
PHOTO_COUNTS = {10: 2, 11: 3, 12: 4, 20: 1}


def _make_catalog(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE AgLibraryRootFolder (id_local INTEGER PRIMARY KEY,
            absolutePath TEXT, name TEXT, relativePathFromCatalog TEXT);
        CREATE TABLE AgLibraryFolder (id_local INTEGER PRIMARY KEY,
            rootFolder INTEGER, pathFromRoot TEXT);
        CREATE TABLE AgLibraryFile (id_local INTEGER PRIMARY KEY, folder INTEGER,
            baseName TEXT, extension TEXT);
        """)
    for rid, abspath, name in ROOTS:
        con.execute("INSERT INTO AgLibraryRootFolder VALUES (?,?,?,'')", (rid, abspath, name))
    for fid, rid, rel in FOLDERS:
        con.execute("INSERT INTO AgLibraryFolder VALUES (?,?,?)", (fid, rid, rel))
    fileid = 0
    for fid, n in PHOTO_COUNTS.items():
        for _ in range(n):
            fileid += 1
            con.execute("INSERT INTO AgLibraryFile VALUES (?,?,?, 'CR3')",
                        (fileid, fid, f"IMG_{fileid:04d}"))
    con.commit()
    con.close()
    return path


def test_rows_carry_the_catalogs_own_roots(tmp_path):
    rows = read_lrcat_tree(_make_catalog(tmp_path / "t.lrcat"))
    assert len(rows) == len(FOLDERS)

    by_path = {r["path"]: r for r in rows}
    heo = by_path["/Volumes/Extreme Pro/eternal wedding/high effort work"]
    assert heo["root"] == "/Volumes/Extreme Pro/eternal wedding/high effort work"
    assert heo["rootName"] == "high effort work"   # Lightroom's name, not a path guess
    assert heo["rel"] == ""                        # the root folder itself
    assert heo["count"] == 2

    r5 = by_path["/Volumes/Extreme Pro/eternal wedding/high effort work/Photo/R5"]
    assert r5["rootName"] == "high effort work"
    # `rel` is RELATIVE — if this ever came back absolute the UI would nest each shoot
    # under a duplicate copy of its own mount path.
    assert r5["rel"] == "Photo/R5"
    assert r5["count"] == 4


def test_roots_on_different_mounts_stay_separate(tmp_path):
    """The failing case: no common prefix, so nothing may collapse to a mount point."""
    rows = read_lrcat_tree(_make_catalog(tmp_path / "t.lrcat"))
    roots = {r["rootName"] for r in rows}
    assert roots == {"high effort work", "2026"}
    assert not any(r["rootName"] in ("Volumes", "Users") for r in rows)
    # Every photo is still accounted for — a re-rooted tree must not lose or double any.
    assert sum(r["count"] for r in rows) == sum(PHOTO_COUNTS.values())

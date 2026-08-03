"""Cull verdicts must land in the catalog as flag + stars + colour label.

Before this, culling results only ever lived inside CullAndEdit and the photographer
had to redo the whole cull by hand in Lightroom.
"""
import inspect
import sqlite3
from pathlib import Path

import pytest

from app.culling import service as cull_service
from app.delivery.catalog_write import CULL_MARKS, write_cull_to_catalog
from app.ingest.job_model import Frame


def _catalog(tmp_path, photos):
    """Minimal Lightroom-shaped catalog: the tables the writer actually joins."""
    p = tmp_path / "t.lrcat"
    con = sqlite3.connect(p)
    con.executescript(
        """
        CREATE TABLE Adobe_images (id_local INTEGER PRIMARY KEY, rootFile INTEGER,
            pick REAL, rating REAL, colorLabels TEXT, touchTime REAL, touchCount INTEGER);
        CREATE TABLE AgLibraryFile (id_local INTEGER PRIMARY KEY, baseName TEXT,
            extension TEXT, folder INTEGER);
        CREATE TABLE AgLibraryFolder (id_local INTEGER PRIMARY KEY, rootFolder INTEGER,
            pathFromRoot TEXT);
        CREATE TABLE AgLibraryRootFolder (id_local INTEGER PRIMARY KEY, absolutePath TEXT);
        INSERT INTO AgLibraryRootFolder VALUES (1, '/shoot/');
        INSERT INTO AgLibraryFolder VALUES (1, 1, '');
        """
    )
    for i, name in enumerate(photos, start=1):
        con.execute("INSERT INTO AgLibraryFile VALUES (?,?,?,1)", (i, name, "ARW"))
        con.execute("INSERT INTO Adobe_images VALUES (?,?,0,NULL,'',NULL,0)", (i, i))
    con.commit()
    con.close()
    return p


def _frame(name, bucket=None):
    f = Frame(raw_path=f"/shoot/{name}.ARW", basename=name, orientation=1)
    f.bucket = bucket
    return f


def _read(p, name):
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    row = con.execute(
        "SELECT ai.pick, ai.rating, ai.colorLabels FROM Adobe_images ai "
        "JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile WHERE lf.baseName = ?",
        (name,)).fetchone()
    con.close()
    return row


@pytest.mark.parametrize("bucket", ["Selected", "Extra", "Rejected"])
def test_each_bucket_writes_flag_stars_and_label(tmp_path, bucket):
    p = _catalog(tmp_path, ["A"])
    r = write_cull_to_catalog(str(p), [_frame("A", bucket)], make_backup=False)
    assert r["ok"] and r["updated"] == 1
    m = CULL_MARKS[bucket]
    assert _read(p, "A") == (m["pick"], m["rating"], m["label"])


def test_the_three_buckets_are_distinguishable(tmp_path):
    """Selected/Extra/Rejected must not collide on any of the three markers, or
    filtering in Lightroom can't tell them apart."""
    for key in ("pick", "rating", "label"):
        vals = [m[key] for m in CULL_MARKS.values()]
        assert len(set(vals)) == len(vals), f"{key} is ambiguous across buckets"


def test_unculled_photos_are_left_alone(tmp_path):
    """A frame with no bucket keeps whatever the photographer already put on it."""
    p = _catalog(tmp_path, ["A", "B"])
    con = sqlite3.connect(p)
    con.execute("UPDATE Adobe_images SET rating=4, colorLabels='Purple' WHERE id_local=2")
    con.commit()
    con.close()
    write_cull_to_catalog(str(p), [_frame("A", "Selected"), _frame("B")], make_backup=False)
    assert _read(p, "B") == (0.0, 4.0, "Purple")


def test_a_locked_catalog_reports_instead_of_raising(tmp_path):
    """Lightroom being open is ordinary and recoverable — never an exception."""
    r = write_cull_to_catalog(str(tmp_path / "nope.lrcat"),
                              [_frame("A", "Selected")], make_backup=False)
    assert r["ok"] is False and "not found" in r["error"]


def test_missing_photos_are_counted_not_fatal(tmp_path):
    p = _catalog(tmp_path, ["A"])
    r = write_cull_to_catalog(str(p), [_frame("A", "Selected"), _frame("GONE", "Extra")],
                              make_backup=False)
    assert r["ok"] and r["updated"] == 1 and r["missing"] == 1


def test_cull_writes_to_catalog_automatically(tmp_path):
    """The write is wired into the end of culling, not left to a manual button."""
    src = inspect.getsource(cull_service.cull_job)
    assert "write_cull_to_catalog" in src
    # ...and it must run AFTER the cull is saved, so a failed write can't lose the cull
    assert src.index("JobState.CULLED") < src.index("write_cull_to_catalog")


def test_a_failed_catalog_write_never_fails_the_cull():
    """The cull is the product; the catalog write is a convenience on top of it.
    The write must sit inside a try/except so a locked catalog can't raise out of
    cull_job and lose a cull that is already computed and saved."""
    src = inspect.getsource(cull_service.cull_job)
    block = src[src.index("catalog_path"):]
    assert block.index("try:") < block.index("write_cull_to_catalog"), \
        "the catalog write must be guarded by try/except"
    assert "except Exception" in block


def test_job_response_exposes_catalog_path():
    """The review screen offers 'Open in Lightroom' after a cull — it needs the path."""
    from app.ingest import router
    src = inspect.getsource(router.api_get_job)
    assert '"catalog_path": job.catalog_path' in src


# --- the photographer's chosen colours -----------------------------------------
def test_chosen_colour_labels_are_used(tmp_path):
    """The Color Labels panel on the job screen must actually reach the catalog. It was
    pure local state — set, rendered, never sent — so the app showed Yellow for Extra
    and wrote Blue."""
    from app.delivery.catalog_write import resolve_marks
    p = _catalog(tmp_path, ["A", "B", "C"])
    frames = [_frame("A", "Selected"), _frame("B", "Extra"), _frame("C", "Rejected")]
    write_cull_to_catalog(str(p), frames, make_backup=False,
                          color_labels={"Selected": "Purple", "Extra": "Yellow",
                                        "Rejected": "Red"})
    assert _read(p, "A")[2] == "Purple"
    assert _read(p, "B")[2] == "Yellow"
    assert _read(p, "C")[2] == "Red"


def test_label_none_writes_no_colour_but_keeps_flag_and_stars(tmp_path):
    p = _catalog(tmp_path, ["A"])
    write_cull_to_catalog(str(p), [_frame("A", "Extra")], make_backup=False,
                          color_labels={"Extra": "None"})
    pick, rating, label = _read(p, "A")
    assert label == "" and pick == 0.0 and rating == 4.0


def test_defaults_match_the_panels_own_defaults():
    """The fallback colours must equal what the Color Labels panel shows before the
    photographer touches it, or the app promises one colour and writes another."""
    shared = (Path(__file__).resolve().parents[2]
              / "frontend" / "src" / "lib" / "bucketColors.js")
    src = shared.read_text()
    i = src.index("export const DEFAULT_LABELS")
    defaults = src[i:src.index("}", i)]
    for bucket in ("Selected", "Extra", "Rejected"):
        colour = CULL_MARKS[bucket]["label"]
        assert f'{bucket}: "{colour}"' in defaults, \
            f"panel default for {bucket} != CULL_MARKS ({colour})"


def test_the_job_carries_the_colours_to_the_write():
    src = inspect.getsource(cull_service.cull_job)
    assert "color_labels=job.color_labels" in src


def test_write_refuses_when_lightroom_has_the_catalog_open(tmp_path):
    """Writing under an open Lightroom is unsafe: LrC shows the change stale and can write
    its in-memory copy back over ours on save, silently reverting the whole cull. The
    presence of `<Catalog>.lrcat.lock` means LrC has it open — refuse and report it."""
    p = _catalog(tmp_path, ["A"])
    lock = p.with_suffix(p.suffix + ".lock")
    lock.write_text("")            # simulate Lightroom holding the catalog open
    r = write_cull_to_catalog(str(p), [_frame("A", "Selected")], make_backup=False)
    assert r["ok"] is False and r.get("lightroom_open") is True
    # ...and the photo is untouched, not half-written.
    assert _read(p, "A") == (0.0, None, "")

    lock.unlink()                  # Lightroom closed -> the write goes through
    r2 = write_cull_to_catalog(str(p), [_frame("A", "Selected")], make_backup=False)
    assert r2["ok"] is True and r2["updated"] == 1

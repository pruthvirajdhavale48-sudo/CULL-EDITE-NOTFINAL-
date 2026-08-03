"""Validate direct-to-catalog develop writes against a synthetic .lrcat.

We can't test on a real Lightroom catalog in CI, so we build a minimal SQLite
DB with the same tables/columns the writer touches and assert: photos are matched
by name, the Lua develop text lands in Adobe_imageDevelopSettings, preset sliders
+ WB/exposure are present, the curve is a flat array, and a rolling backup is made.
"""
import sqlite3
from pathlib import Path

from app.delivery import catalog_write as cw
from app.ingest.job_model import Frame


def _make_catalog(path: Path, files):
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE AgLibraryFile (id_local INTEGER PRIMARY KEY, baseName TEXT,
            extension TEXT, folder INTEGER);
        CREATE TABLE Adobe_images (id_local INTEGER PRIMARY KEY, rootFile INTEGER);
        CREATE TABLE Adobe_imageDevelopSettings (id_local INTEGER PRIMARY KEY,
            image INTEGER, id_global TEXT, text TEXT, digest TEXT,
            hasDevelopAdjustments INTEGER, hasDevelopAdjustmentsEx REAL,
            processVersion TEXT, whiteBalance TEXT,
            historySettingsID INTEGER, validatedForVersion TEXT);
        CREATE TABLE Adobe_libraryImageDevelopHistoryStep (id_local INTEGER PRIMARY KEY,
            id_global TEXT, image INTEGER, dateCreated REAL, name TEXT,
            hasDevelopAdjustments INTEGER, hasMasks INTEGER, relValueString TEXT,
            valueString TEXT, text TEXT, digest TEXT);
        """)
    for i, (base, ext) in enumerate(files, start=1):
        con.execute("INSERT INTO AgLibraryFile VALUES (?,?,?,1)", (i, base, ext))
        con.execute("INSERT INTO Adobe_images VALUES (?,?)", (100 + i, i))
        con.execute("INSERT INTO Adobe_imageDevelopSettings "
                    "(id_local, image, hasDevelopAdjustments, hasDevelopAdjustmentsEx, validatedForVersion) "
                    "VALUES (?,?,0,-1.0,'1300000')", (200 + i, 100 + i))
    con.commit()
    con.close()


def _frame(name):
    return Frame(basename=f"{name}.CR3", raw_path=f"/shoot/{name}.CR3", preview_path=None,
                 bucket="Extra", resolved_temp=3927, resolved_tint=3, resolved_exposure=-0.01)


PRESET = {
    "attrs": {"Contrast2012": "-5", "Highlights2012": "-31", "Whites2012": "-59",
              "Vibrance": "+21", "Stubbed": "true", "Name": "junk", "UUID": "x",
              "Exposure2012": "-9.99"},  # _CONTROLLED -> must be overridden
    "elements": [
        "<crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 4</rdf:li><rdf:li>255, 247</rdf:li></rdf:Seq></crs:ToneCurvePV2012>",
        '<crs:Look><rdf:Description crs:Name="G x Pack 06 Profile 3" crs:Amount="1" crs:UUID="ABC"></rdf:Description></crs:Look>',
    ],
    "color_profile": "G x Pack 06 Profile 3",
}


def test_writes_develop_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "DATA_DIR", tmp_path / "appdata")
    cat = tmp_path / "shoot.lrcat"
    _make_catalog(cat, [("TJSD6030", "CR3"), ("TJSD6050", "CR3")])

    frames = [_frame("TJSD6030"), _frame("TJSD6050"), _frame("NOT_IN_CATALOG")]
    rep = cw.write_to_catalog(str(cat), frames, preset=PRESET,
                              color_profile="G x Pack 06 Profile 3",
                              step_name="Preset: G preset 6 profile 3")

    assert rep["ok"] is True
    assert rep["updated"] == 2
    assert rep["missing"] == 1
    assert rep["backup"] and Path(rep["backup"]).exists()   # rolling backup made

    con = sqlite3.connect(cat)
    rows = con.execute(
        "SELECT text, digest, hasDevelopAdjustments, whiteBalance, historySettingsID, "
        "validatedForVersion, hasDevelopAdjustmentsEx "
        "FROM Adobe_imageDevelopSettings WHERE image=101").fetchone()
    text, digest, has_adj, wb, hist_id, validated, has_adj_ex = rows

    assert has_adj == 1 and wb == "Custom"
    assert has_adj_ex == 1.0      # drives the grid "edited" badge + Before/After
    assert digest and len(digest) == 32
    # Native-edit bookkeeping so Lightroom trusts it (doesn't reset on open):
    assert validated == "1300000"                      # copied from catalog's own value
    assert hist_id is not None                          # points at a history step
    step = con.execute(
        "SELECT image, text, hasDevelopAdjustments, name FROM Adobe_libraryImageDevelopHistoryStep "
        # `historySettingsID` holds the step's id_global UUID, not its id_local —
        # that's what Lightroom itself writes, and matching it is what stops LrC
        # discarding the edit on catalog open.
        "WHERE id_global=?", (hist_id,)).fetchone()
    con.close()
    # snapshot must be present in `text` (blank text crashes Lightroom); name reads as a preset
    assert step and step[0] == 101 and "Contrast2012 = -5," in step[1] and step[2] == 1
    assert step[3] == "Preset: G preset 6 profile 3"
    # preset sliders present, as Lua numbers (not strings)
    assert "Contrast2012 = -5," in text
    assert "Highlights2012 = -31," in text
    assert "Vibrance = 21," in text
    # AI WB/exposure override present, preset's Exposure -9.99 discarded
    assert 'WhiteBalance = "Custom",' in text
    assert "Temperature = 3927," in text
    assert "Tint = 3," in text
    assert "Exposure2012 = -0.01," in text
    assert "-9.99" not in text
    # identity junk stripped
    assert "Stubbed" not in text and '"junk"' not in text
    # tone curve flattened to an int array
    assert "ToneCurvePV2012 = {" in text and "\t\t0,\n\t\t4," in text
    # Look profile carried as a nested table
    assert "Look = {" in text and 'Name = "G x Pack 06 Profile 3",' in text


def _history(cat: Path, base: str):
    con = sqlite3.connect(cat)
    rows = con.execute(
        "SELECT h.name FROM Adobe_libraryImageDevelopHistoryStep h "
        "JOIN Adobe_images i ON i.id_local = h.image "
        "JOIN AgLibraryFile f ON f.id_local = i.rootFile "
        "WHERE f.baseName = ? ORDER BY h.dateCreated, h.id_local", (base,)).fetchall()
    con.close()
    return [r[0] for r in rows]


def test_keep_edits_appends_history_never_deletes(tmp_path, monkeypatch):
    """The exact workflow: edit, dislike it and RESET every photo, edit again.

    Every step — the first edit, the manual Reset, the second edit — must survive in the
    History panel. The old code deleted our prior step + any 'Reset Settings' on each run,
    wiping the photographer's reset and previous edit. Keep-edits mode must append only.
    """
    monkeypatch.setattr(cw, "DATA_DIR", tmp_path / "appdata")
    cat = tmp_path / "shoot.lrcat"
    _make_catalog(cat, [("IMG_1", "CR3")])

    cw.write_to_catalog(str(cat), [_frame("IMG_1")], make_backup=False,
                        step_name="Preset: LKO", keep_edits=True)
    assert _history(cat, "IMG_1") == ["Preset: LKO"]

    # The photographer resets the photo by hand in Lightroom.
    con = sqlite3.connect(cat)
    img = con.execute("SELECT id_local FROM Adobe_images WHERE rootFile=1").fetchone()[0]
    nxt = con.execute("SELECT COALESCE(MAX(id_local),0)+1 "
                      "FROM Adobe_libraryImageDevelopHistoryStep").fetchone()[0]
    con.execute("INSERT INTO Adobe_libraryImageDevelopHistoryStep "
                "(id_local,id_global,image,dateCreated,name,hasDevelopAdjustments) "
                "VALUES (?,?,?,?,?,0)", (nxt, "RESETUUID", img, 9e8, "Reset Settings"))
    con.commit(); con.close()

    # ...then edits again with a different preset.
    cw.write_to_catalog(str(cat), [_frame("IMG_1")], make_backup=False,
                        step_name="Preset: G preset 6", keep_edits=True)

    h = _history(cat, "IMG_1")
    assert "Preset: LKO" in h, "the first edit was deleted on the second run"
    assert "Reset Settings" in h, "the photographer's manual Reset was deleted"
    assert "Preset: G preset 6" in h, "the new edit is missing"
    assert len(h) == 3, f"expected all three steps, got {h}"


def test_missing_catalog_is_reported(tmp_path):
    rep = cw.write_to_catalog(str(tmp_path / "nope.lrcat"), [_frame("X")])
    assert rep["ok"] is False and rep["updated"] == 0


def test_wal_write_is_durable_on_reopen(tmp_path, monkeypatch):
    """Lightroom catalogs use WAL. Our write must survive a fresh reopen (i.e. be
    checkpointed into the main .lrcat), or LrC won't see the edits on catalog open."""
    monkeypatch.setattr(cw, "DATA_DIR", tmp_path / "appdata")
    cat = tmp_path / "wal.lrcat"
    con = sqlite3.connect(cat)
    con.execute("PRAGMA journal_mode=WAL")
    _make_tables = """
        CREATE TABLE AgLibraryFile(id_local INTEGER PRIMARY KEY, baseName TEXT, extension TEXT, folder INTEGER);
        CREATE TABLE Adobe_images(id_local INTEGER PRIMARY KEY, rootFile INTEGER);
        CREATE TABLE Adobe_imageDevelopSettings(id_local INTEGER PRIMARY KEY, image INTEGER,
            text TEXT, digest TEXT, hasDevelopAdjustments INTEGER, processVersion TEXT, whiteBalance TEXT);
    """
    con.executescript(_make_tables)
    con.execute("INSERT INTO AgLibraryFile VALUES(1,'TJSD6030','CR3',1)")
    con.execute("INSERT INTO Adobe_images VALUES(101,1)")
    con.execute("INSERT INTO Adobe_imageDevelopSettings(id_local,image,hasDevelopAdjustments) VALUES(201,101,0)")
    con.commit()
    con.close()

    rep = cw.write_to_catalog(str(cat), [_frame("TJSD6030")],
                              preset={"attrs": {"Contrast2012": "-5"}, "elements": []})
    assert rep["ok"] and rep["updated"] == 1
    assert rep["journal_mode"] == "wal"

    # Brand-new read-only connection must see the develop text.
    con2 = sqlite3.connect(f"file:{cat.as_posix()}?mode=ro", uri=True)
    row = con2.execute("SELECT text, hasDevelopAdjustments FROM Adobe_imageDevelopSettings WHERE image=101").fetchone()
    con2.close()
    assert row and "Contrast2012 = -5," in row[0] and row[1] == 1

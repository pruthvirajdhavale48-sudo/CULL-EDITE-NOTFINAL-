"""Editing a catalog whose RAW originals are offline.

The photographer's rule: **whether the RAW is there or only a preview, edit it.** Writing
develop settings into a .lrcat never needs the original file — the catalog write matches by
basename. Pixels are only needed to ANALYSE, and Lightroom keeps two caches of those.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.delivery.catalog_write import develop_lua
from app.ingest.job_model import Frame, WBAsShot
from app.wb.resolver import _tint_anchor, _wb_anchor


def test_no_wb_anchor_means_no_wb_is_written():
    """The bug this guards: a photo with no camera neutral (editing from Lightroom's
    RENDERED previews, which carry no WB information) used to fall back to a flat
    5500 K / tint 0 and write it.

    That is not a neutral default — it silently replaced the true white balance of every
    photo in the shoot with a guess. No anchor must mean no opinion.
    """
    f = Frame(raw_path="/offline/drive/X.CR3", basename="X")
    f.resolved_temp = None
    f.resolved_tint = None

    lua = develop_lua(f, None, None, None)
    assert "Temperature" not in lua, "wrote a guessed white balance with no anchor"
    assert "Tint = " not in lua
    assert 'WhiteBalance = "Custom"' not in lua


def test_a_measured_wb_is_still_written():
    f = Frame(raw_path="/offline/drive/X.CR3", basename="X")
    f.resolved_temp = 6565.0
    f.resolved_tint = -0.8

    lua = develop_lua(f, None, None, None)
    assert "Temperature = 6565" in lua
    assert 'WhiteBalance = "Custom"' in lua


def test_smart_preview_wb_anchors_the_frame():
    """A Smart Preview DNG carries AsShotNeutral + ColorMatrix2, so an offline edit gets a
    real per-photo white balance rather than one constant for the whole wedding."""
    f = Frame(raw_path="/offline/X.CR3", basename="X")
    f.wb = WBAsShot(temp_from_raw=6565.2, tint_from_raw=-0.8)
    assert _wb_anchor(f) == pytest.approx(6565.2)
    assert _tint_anchor(f) == pytest.approx(-0.8)


def test_the_original_file_is_never_required_to_write_an_edit():
    """The catalog write matches by basename. An offline RAW path is fine."""
    f = Frame(raw_path="/Volumes/UnpluggedDrive/DCIM/100CANON/X.CR3", basename="X")
    assert not Path(f.raw_path).exists()
    f.resolved_temp = 5200.0
    f.resolved_tint = 4.0
    f.develop = {"contrast": 12.0}

    lua = develop_lua(f, None, None, None)
    assert "Temperature = 5200" in lua
    assert "Contrast2012 = 12" in lua


def test_rendered_previews_are_indexed_by_the_same_uuid_as_smart_previews(tmp_path):
    """Lightroom's render cache is keyed on AgLibraryFile.id_global — the same key Smart
    Previews use — and the files are plain JPEGs despite having no extension."""
    from app.ingest.lr_preview_source import _NAME_RE, _index

    lrdata = tmp_path / "Cat Previews.lrdata"
    shard = lrdata / "3" / "381E"
    shard.mkdir(parents=True)
    uuid = "381E6899-17EC-4EC5-BE8B-EBF5CEE0076C"
    (shard / f"{uuid}-abc123_256").write_bytes(b"x")      # thumbnail: too small
    (shard / f"{uuid}-abc123_1024").write_bytes(b"x")
    (shard / f"{uuid}-abc123_2048").write_bytes(b"x")

    assert _NAME_RE.match(f"{uuid}-abc123_1024")
    idx = _index(lrdata)
    # The BIGGEST usable render wins; the 256 thumbnail is ignored.
    assert idx[uuid][0] == 2048

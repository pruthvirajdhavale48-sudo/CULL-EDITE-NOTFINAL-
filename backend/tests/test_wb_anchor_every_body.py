"""Every camera body must get a white-balance anchor, including from Smart Previews.

LibRaw refuses Adobe's lossy DNGs, which is what a Smart Preview is. On the newer bodies that
was EVERY file (Sony ILCE-7M4/7RM5/7RM3A/7CM2/7RM4/FX3, Canon R6 Mark II, 5D Mark III/IV: 80 of
80 sampled), so editing with the originals offline had no anchor at all for those cameras. The
reader now falls back to the DNG's own tags — the same numbers training anchored on.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.ingest import exif
from app.ingest.preview_decode import as_shot_temp_tint

CATALOGS = Path("/Volumes/Work/aftershoot training catalog")


def _smart_previews(limit=6):
    if not CATALOGS.is_dir():
        return []
    out = []
    for lrdata in CATALOGS.rglob("* Smart Previews.lrdata"):
        for dng in lrdata.rglob("*.dng"):
            out.append(dng)
            if len(out) >= limit:
                return out
    return out


def test_smart_previews_get_an_anchor_matching_the_training_one():
    previews = _smart_previews()
    if not previews:
        pytest.skip("no Smart Previews available")
    for dng in previews:
        got = exif.raw_white_balance(dng)
        assert got and got.get("temp_from_raw"), f"no anchor for {dng.name}"
        train = as_shot_temp_tint(str(dng))
        assert train is not None
        assert abs(got["temp_from_raw"] - train[0]) <= 0.1      # same number training used
        assert abs(got["tint_from_raw"] - train[1]) <= 0.1


def test_a_file_libraw_cannot_open_falls_back_to_the_dng_tags(monkeypatch, tmp_path):
    previews = _smart_previews(1)
    if not previews:
        pytest.skip("no Smart Previews available")
    import rawpy

    def boom(*a, **k):
        raise rawpy.LibRawIOError(b"Input/output error")

    monkeypatch.setattr(rawpy, "imread", boom)
    got = exif.raw_white_balance(previews[0])
    assert got and got["temp_from_raw"] == pytest.approx(as_shot_temp_tint(str(previews[0]))[0], abs=0.1)


def test_an_unreadable_file_still_returns_nothing_rather_than_a_guess(tmp_path):
    junk = tmp_path / "not_a_raw.arw"
    junk.write_bytes(b"not a raw file at all")
    assert exif.raw_white_balance(junk) is None

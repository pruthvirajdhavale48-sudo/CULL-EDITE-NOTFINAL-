"""Culling several catalog folders as ONE session.

A shoot is often split across card folders (100EOSR6, 101EOSR6, ...). Culling them one at
a time ranks each card against itself instead of the whole shoot, so the picker is
multi-select and the extra folders are unioned at ingest. Single-folder behaviour must stay
byte-identical, and old job files (no extra_folders key) must still load.
"""
from __future__ import annotations

import json

from app.ingest.job_model import Job
from app.ingest.service import create_job


def test_extras_are_stored_and_deduped():
    j = create_job("Shoot", "/tmp/a", extra_folders=["/tmp/b", "/tmp/c", "/tmp/b", "/tmp/a"])
    assert j.source_folder.endswith("/a")
    names = [p.split("/")[-1] for p in j.extra_folders]
    assert names == ["b", "c"], "duplicates and the primary must not repeat"


def test_single_folder_is_unchanged():
    j = create_job("Solo", "/tmp/only")
    assert j.extra_folders == []


def test_round_trips_through_save_and_load():
    j = create_job("Shoot", "/tmp/a", extra_folders=["/tmp/b"])
    r = Job.load(j.id)
    assert [p.split("/")[-1] for p in r.extra_folders] == ["b"]


def test_old_job_file_without_extra_folders_still_loads():
    """Back-compat: jobs written before this feature have no extra_folders key."""
    j = create_job("Legacy", "/tmp/legacy")
    d = json.loads(j.path.read_text())
    d.pop("extra_folders", None)
    j.path.write_text(json.dumps(d))
    r = Job.load(j.id)
    assert r.extra_folders == []


def test_api_body_accepts_extra_folders():
    from app.ingest.router import CreateJobBody
    b = CreateJobBody(name="n", source_folder="/tmp/a", extra_folders=["/tmp/b"])
    assert b.extra_folders == ["/tmp/b"]
    assert CreateJobBody(name="n", source_folder="/tmp/a").extra_folders is None

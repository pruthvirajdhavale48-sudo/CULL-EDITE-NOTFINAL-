"""History shows RUNS, not folders.

One click of Edit on a wedding catalog fans out into a backend job PER SUBFOLDER, so
History was listing twenty rows for one action — and the run the photographer actually
started was nowhere to be seen.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.ingest.job_model import Job, _run_keys, _worst_state


def _job(jid, kind="edit", folder="/cat/A", catalog=None, run_id=None,
         state="delivered", frames=10, minutes=0):
    at = (datetime(2026, 7, 14, 12, 0, tzinfo=timezone.utc)
          + timedelta(minutes=minutes)).isoformat()
    return {"id": jid, "name": folder.split("/")[-1], "kind": kind, "state": state,
            "created_at": at, "updated_at": at, "frame_count": frames,
            "source_folder": folder, "catalog_path": catalog, "run_id": run_id,
            "run_label": None, "progress": {}, "cull_counts": None,
            "delivered": frames, "errors": []}


def test_jobs_of_one_click_collapse_into_one_row():
    jobs = [_job(f"j{i}", folder=f"/cat/100CANON-{i}", catalog="/cat/W.lrcat",
                 run_id="run-1", frames=50) for i in range(20)]
    keys = _run_keys(jobs)
    assert len(set(keys.values())) == 1, "20 folders of one click made 20 History rows"


def test_legacy_jobs_are_reconstructed_into_runs():
    """The rows already in the photographer's History predate run_id. Consecutive jobs on
    the same catalog, seconds apart, were one click."""
    jobs = [_job(f"j{i}", folder=f"/cat/100CANON-{i}", catalog="/cat/W.lrcat",
                 minutes=i) for i in range(5)]
    assert len(set(_run_keys(jobs).values())) == 1


def test_a_separate_edit_a_week_later_is_its_own_run():
    """...but the same wedding edited again later must NOT be welded onto the first."""
    jobs = [_job("a", catalog="/cat/W.lrcat", minutes=0),
            _job("b", catalog="/cat/W.lrcat", minutes=60 * 24 * 7)]
    assert len(set(_run_keys(jobs).values())) == 2


def test_culls_and_edits_of_the_same_catalog_stay_apart():
    jobs = [_job("a", kind="cull", catalog="/cat/W.lrcat", minutes=0),
            _job("b", kind="edit", catalog="/cat/W.lrcat", minutes=1)]
    assert len(set(_run_keys(jobs).values())) == 2


def test_a_run_is_only_done_when_every_folder_is():
    """A run whose 19 folders delivered but whose 20th died mid-ingest is NOT delivered.
    Calling it that is how a photographer loses a folder without ever being told."""
    assert _worst_state(["delivered"] * 19 + ["ingesting"]) == "ingesting"
    assert _worst_state(["delivered"] * 19 + ["error"]) == "error"
    assert _worst_state(["delivered", "delivered"]) == "delivered"
    assert _worst_state([]) == "created"


def test_run_totals_are_summed_across_its_folders(tmp_path, monkeypatch):
    import app.ingest.job_model as jm

    jobs = [_job("a", catalog="/cat/W.lrcat", run_id="r1", frames=100),
            _job("b", catalog="/cat/W.lrcat", run_id="r1", frames=250)]
    monkeypatch.setattr(jm.Job, "list_all", staticmethod(lambda: jobs))

    runs = jm.Job.list_runs()
    assert len(runs) == 1
    r = runs[0]
    assert r["frame_count"] == 350, "photo counts weren't summed across the run"
    assert r["folder_count"] == 2
    # Named after the CATALOG — "100CANON" twenty times tells the photographer nothing.
    assert r["name"] == "W"
    assert r["resume_job_id"] is None      # everything delivered


def test_clear_only_touches_the_kind_asked_for(monkeypatch):
    """Wiping the culls while the photographer is looking at a list of edits is the kind of
    thing you only get to do to someone once."""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.ingest.service import create_job

    culls = [create_job(f"c{i}", "/tmp", kind="cull") for i in range(3)]
    edits = [create_job(f"e{i}", "/tmp", kind="edit") for i in range(2)]

    c = TestClient(app)
    r = c.post("/jobs/clear", json={"kind": "cull"})
    assert r.status_code == 200
    assert r.json()["deleted"] >= 3      # other tests share the temp jobs dir

    left = {j["id"] for j in Job.list_all()}
    assert not any(j.id in left for j in culls), "culls survived a cull clear"
    assert all(j.id in left for j in edits), "clearing culls also deleted the edits"


def test_clear_never_deletes_a_running_job(monkeypatch):
    """Yanking a job's record out from under its worker mid-run."""
    from fastapi.testclient import TestClient

    from app import pipeline_runner
    from app.main import app
    from app.ingest.service import create_job

    alive = create_job("running", "/tmp", kind="edit")
    done = create_job("done", "/tmp", kind="edit")
    monkeypatch.setattr(pipeline_runner, "is_running", lambda jid: jid == alive.id)

    r = TestClient(app).post("/jobs/clear", json={"kind": "edit"}).json()
    assert r["skipped_running"] == 1
    ids = {j["id"] for j in Job.list_all()}
    assert alive.id in ids, "deleted a job that was still running"
    assert done.id not in ids


def test_an_unfinished_folder_is_the_one_offered_for_resume(tmp_path, monkeypatch):
    import app.ingest.job_model as jm

    jobs = [_job("a", catalog="/cat/W.lrcat", run_id="r1", state="delivered"),
            _job("b", catalog="/cat/W.lrcat", run_id="r1", state="ingesting"),
            _job("c", catalog="/cat/W.lrcat", run_id="r1", state="delivered")]
    monkeypatch.setattr(jm.Job, "list_all", staticmethod(lambda: jobs))

    r = jm.Job.list_runs()[0]
    assert r["state"] == "ingesting"
    assert r["resume_job_id"] == "b", "Continue would have skipped the stalled folder"

"""Production slowness fix: Job.list_all()'s summary cache used to live ONLY in memory, so
every backend restart started it empty. Measured on this machine with 972 accumulated job
files: 25-57s of blocking disk I/O on the very first /jobs call after every restart — and a
restart is not rare here (a code fix routinely needs one). The dock/History poll this
endpoint every couple of seconds, so that first slow call queued up repeated polls and froze
the whole UI. Persisting the cache to a sidecar file cuts a cold restart to ~1s (only file
stats, not full re-parses) — these tests pin the disk round-trip, not the wall-clock number.
"""
from __future__ import annotations

import json

import pytest

from app.ingest.job_model import Job, JOBS_DIR
import app.ingest.job_model as job_model


@pytest.fixture(autouse=True)
def _reset_cache_state(monkeypatch):
    """Never touch the real in-memory cache, and always start as if freshly imported."""
    monkeypatch.setattr(job_model, "_LIST_SUMMARY_CACHE", {})
    monkeypatch.setattr(job_model, "_list_cache_loaded_from_disk", False)
    yield


def _make_job_file(jid: str, name: str = "test") -> None:
    j = Job(id=jid, name=name, source_folder="/x")
    j.save()


def test_list_all_persists_a_cache_file(tmp_path_factory):
    _make_job_file("persist1")
    Job.list_all()
    assert job_model._LIST_CACHE_FILE.exists(), (
        "list_all() must write the sidecar cache so a restart doesn't start cold")


def test_a_fresh_process_reuses_the_disk_cache_without_reparsing(monkeypatch):
    """The load-bearing behaviour: simulate a restart (empty in-memory cache, cache-file
    flag reset) and confirm the summary for an UNCHANGED job comes from disk, not a
    fresh json.loads() of the job file."""
    _make_job_file("persist2", name="original-name")
    Job.list_all()   # first pass: cold, writes the sidecar

    # Simulate the restart.
    monkeypatch.setattr(job_model, "_LIST_SUMMARY_CACHE", {})
    monkeypatch.setattr(job_model, "_list_cache_loaded_from_disk", False)

    read_calls = []
    real_read_text = job_model.Path.read_text
    def spy_read_text(self, *a, **k):
        read_calls.append(self.name)
        return real_read_text(self, *a, **k)
    monkeypatch.setattr(job_model.Path, "read_text", spy_read_text)

    jobs = Job.list_all()
    assert any(j["id"] == "persist2" for j in jobs)
    job_files_read = [n for n in read_calls if n != job_model._LIST_CACHE_FILE.name]
    assert job_files_read == [], (
        f"an unchanged job file must be served from the disk cache, not re-read: {job_files_read}")


def test_a_changed_job_file_is_still_re_parsed_after_a_restart(monkeypatch):
    """The disk cache must not go stale: a job that changed since the cache was written
    (mtime/size differ) still gets re-read."""
    _make_job_file("persist3", name="v1")
    Job.list_all()

    j = Job.load("persist3")
    j.name = "v2 — changed after the cache was saved"
    j.save()

    monkeypatch.setattr(job_model, "_LIST_SUMMARY_CACHE", {})
    monkeypatch.setattr(job_model, "_list_cache_loaded_from_disk", False)

    jobs = Job.list_all()
    got = next(j for j in jobs if j["id"] == "persist3")
    assert got["name"] == "v2 — changed after the cache was saved"


def test_a_deleted_job_file_is_pruned_from_the_persisted_cache(monkeypatch):
    """Clearing History must not leave the disk cache growing forever with entries for
    files that no longer exist."""
    _make_job_file("persist4")
    Job.list_all()
    assert "persist4.json" in job_model._LIST_SUMMARY_CACHE

    (JOBS_DIR / "persist4.json").unlink()
    # Force a miss on some OTHER file so the prune/save branch actually runs this pass.
    _make_job_file("persist5")
    Job.list_all()

    raw = json.loads(job_model._LIST_CACHE_FILE.read_text())
    assert "persist4.json" not in raw, "a deleted job's entry must not survive in the sidecar cache"


def test_a_non_job_json_file_is_not_reread_forever(monkeypatch):
    """A file in JOBS_DIR that fails to parse as a job (e.g. a *_debug_report.json
    sidecar) must be cached as "not a job" too — measured on this machine: 673 of 1645
    *.json files under the real JOBS_DIR are exactly this, and before this fix a failed
    parse was never cached at all, so it was re-read and re-fail-parsed on EVERY call."""
    (JOBS_DIR / "not_a_job_debug_report.json").write_text(json.dumps({"unrelated": "data"}))
    _make_job_file("negcache1")

    Job.list_all()   # first pass: must attempt-and-fail the non-job file once
    assert "not_a_job_debug_report.json" in job_model._LIST_SUMMARY_CACHE
    assert job_model._LIST_SUMMARY_CACHE["not_a_job_debug_report.json"][1] is None

    read_calls = []
    real_read_text = job_model.Path.read_text
    def spy_read_text(self, *a, **k):
        read_calls.append(self.name)
        return real_read_text(self, *a, **k)
    monkeypatch.setattr(job_model.Path, "read_text", spy_read_text)

    jobs = Job.list_all()   # second pass, SAME process: must not re-read the non-job file
    assert all(j["id"] != "not_a_job_debug_report" for j in jobs)
    assert "not_a_job_debug_report.json" not in read_calls

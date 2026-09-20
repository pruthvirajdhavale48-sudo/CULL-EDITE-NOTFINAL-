"""Background WB must persist terminal status for polling clients."""
from types import SimpleNamespace

from app import pipeline_runner as runner
from app.wb import resolver


def make_job():
    job = SimpleNamespace(id="test", frames=[object()], options={}, errors=[],
                          progress={}, state="ingested", saves=[])
    job.save = lambda: job.saves.append(dict(job.progress))
    return job


def test_wb_background_reports_completion(monkeypatch):
    job = make_job()
    monkeypatch.setattr(runner.Job, "load", lambda _: job)
    def resolve(job, progress_cb):
        assert job.options["wb_skin"] is True
        progress_cb("wb", 1, 1, "Resolved")
        return job
    monkeypatch.setattr(resolver, "resolve_job", resolve)
    runner._run_wb("test", {"wb_skin": True})
    assert job.progress["stage"] == "wb_done"
    assert any(p["stage"] == "wb" for p in job.saves)


def test_wb_background_reports_failure(monkeypatch):
    job = make_job()
    monkeypatch.setattr(runner.Job, "load", lambda _: job)
    def resolve(*args, **kwargs):
        raise RuntimeError("decode failed")
    monkeypatch.setattr(resolver, "resolve_job", resolve)
    runner._run_wb("test", {})
    assert job.state == "error"
    assert job.progress["stage"] == "error"
    assert "decode failed" in job.errors

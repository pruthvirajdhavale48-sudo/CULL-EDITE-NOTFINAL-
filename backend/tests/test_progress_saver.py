"""The progress throttle must never swallow the update that carries the file count.

The bug: import looked hung at 0% / "starting…". The runner opens with total=0, ingest
discovers the count in ~50 ms and reports it, but that update fell inside the 0.6 s
throttle window and neither escape hatch fired (`done >= total` is `0 >= 2379`), so it
was dropped. The next save was the first completed chunk — ~10 s later on an external
drive. The UI polls the saved job.json, so it showed total:0 -> "starting…", 0% the
whole time. The count was known in 50 ms; it just wasn't visible.
"""
from __future__ import annotations

from app.pipeline_runner import _progress_saver


class _FakeJob:
    """Records every save so we can assert what the UI would actually have polled."""
    def __init__(self):
        self.progress = {}
        self.saved = []

    def save(self):
        self.saved.append(dict(self.progress))


def test_the_file_count_is_saved_immediately_not_throttled():
    """The exact reported sequence: total=0, then 50 ms later the real count."""
    j = _FakeJob()
    prog = _progress_saver(j, min_interval=0.6)

    prog("ingest", 0, 0, "Preparing thumbnails…")     # runner's opener
    prog("ingest", 0, 2379, "Found 2379 files")       # ingest, ~50 ms later

    totals = [s["total"] for s in j.saved]
    assert 2379 in totals, (
        "the file count was dropped by the throttle — the UI stays on 'starting…' "
        f"until a chunk finishes ~10s later. saved: {totals}")


def test_a_stage_change_is_never_throttled():
    """Moving ingest -> cluster -> cull must show up even if it lands mid-window."""
    j = _FakeJob()
    prog = _progress_saver(j, min_interval=0.6)
    prog("ingest", 10, 100, "Reading")
    prog("cluster", 100, 100, "Clustering")           # immediately after
    assert [s["stage"] for s in j.saved].count("cluster") == 1


def test_ordinary_updates_are_still_throttled():
    """The throttle must keep doing its job — 60 chunk updates must not mean 60 disk
    writes, or a large import spends its time saving JSON."""
    j = _FakeJob()
    prog = _progress_saver(j, min_interval=10.0)      # nothing should pass on time
    prog("ingest", 0, 500, "start")                   # total change -> saves
    before = len(j.saved)
    for d in range(1, 40):
        prog("ingest", d, 500, "Reading")             # same stage, same total
    assert len(j.saved) == before, "same-stage same-total updates must be throttled"


def test_completion_always_saves():
    j = _FakeJob()
    prog = _progress_saver(j, min_interval=10.0)
    prog("ingest", 0, 500, "start")
    prog("ingest", 500, 500, "done")                  # done >= total -> must save
    assert j.saved[-1]["done"] == 500

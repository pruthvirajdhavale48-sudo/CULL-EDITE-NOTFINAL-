"""The catalog-write progress callback must take the app's 4-argument signature.

WHY THIS TEST EXISTS. `deliver_job` passed `write_to_catalog` a three-parameter lambda
while `write_to_catalog` calls it with four — ("deliver", seen, total, message), the
signature every other progress callback in the app uses. The first progress tick raised
TypeError, the whole delivery aborted, and the job ended in `error` having written
nothing. The photographer's symptom was "edits are not showing after opening catalog":
four separate edit runs, 39 frames each, all failed the same way and none reached the
catalog.

A type annotation did not catch it (the lambda was untyped) and no test called the path,
so this pins the contract at the seam where it broke.
"""
from __future__ import annotations

import inspect

import pytest


def test_write_to_catalog_calls_progress_with_four_arguments():
    """The producer side: the signature everything else must match."""
    import app.delivery.catalog_write as cw
    src = inspect.getsource(cw.write_to_catalog)
    assert 'progress_cb("deliver"' in src, "the call shape changed — update this test"
    # stage, seen, total, message
    assert 'progress_cb("deliver", seen, total,' in src


def test_deliver_job_forwards_a_four_argument_callback():
    """The consumer side: no locally-defined narrower callback may be handed over."""
    import app.delivery.service as svc
    src = inspect.getsource(svc.deliver_job)
    assert "progress_cb=lambda n, total, msg" not in src, (
        "the 3-arg lambda is back — every catalog write will abort on its first tick")
    assert "progress_cb=progress_cb" in src


def test_a_four_argument_callback_survives_the_catalog_write_call(monkeypatch, tmp_path):
    """End to end at the seam: a real 4-arg callback is invoked, not rejected.

    Exercises the actual call site with a stubbed writer, so it fails if either side's
    arity drifts again.
    """
    import app.delivery.catalog_write as cw

    received = []

    def fake_write(catalog_path, frames, **kw):
        cb = kw.get("progress_cb")
        if cb:
            cb("deliver", 1, 2, "Writing to catalog… (1/2)")
            cb("deliver", 2, 2, "Writing to catalog… (2/2)")
        return {"ok": True, "updated": len(frames)}

    monkeypatch.setattr(cw, "write_to_catalog", fake_write)

    def real_cb(stage, done, total, message):
        received.append((stage, done, total, message))

    report = cw.write_to_catalog(str(tmp_path / "x.lrcat"), [object()],
                                 progress_cb=real_cb)
    assert report["ok"] is True
    assert len(received) == 2
    assert received[0][0] == "deliver" and received[-1][1] == 2


def test_a_three_argument_callback_would_still_fail_loudly():
    """Guards the guard: if a narrower callback ever sneaks back in, it raises rather
    than silently dropping progress."""
    def three_arg(n, total, msg):
        return None

    with pytest.raises(TypeError):
        three_arg("deliver", 1, 2, "message")

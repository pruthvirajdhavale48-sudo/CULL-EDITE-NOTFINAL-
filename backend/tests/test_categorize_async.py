"""Increment 2: async, resumable, cancellable, cached classification.

The contract tests at the bottom are the ones that matter most. Classification is an
additive metadata track bolted onto a working cull, and the cull's output must be
byte-identical whether classification succeeds, fails, is cancelled, or is unavailable
altogether. If any of those four ever diverges, the feature must not ship.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from app.culling.categorize import cache as C
from app.culling.categorize.runstate import (CANCELLED, COMPLETED, FAILED, PENDING,
                                             ClassificationRun)
from app.culling.categorize.taxonomy import load as load_taxonomy
from app.culling.categorize.worker import classify_async, frame_key, snapshot_signals


# --------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Never touch the real cache — these tests count model calls."""
    d = tmp_path / "ccache"
    monkeypatch.setattr(C, "CACHE_DIR", d)
    C._hash_memo.clear()
    yield d


class FakeFace:
    def __init__(self, area_frac=0.24, frontality=0.9):
        self.area_frac = area_frac
        self.frontality = frontality
        self.embedding = None


class FakeSig:
    def __init__(self, faces=None, sharpness=5000.0):
        self.faces = list(faces if faces is not None else [FakeFace()])
        self.sharpness = sharpness


def make_frames(tmp_path, n, start=0, content=None):
    """Frames with REAL preview files, so content hashing is exercised for real."""
    frames = []
    for i in range(start, start + n):
        p = tmp_path / f"IMG_{i:04d}.jpg"
        p.write_bytes((content or f"pixels-{i}").encode() * 8)
        f = type("F", (), {})()
        f.basename = f"IMG_{i:04d}"
        f.raw_path = str(tmp_path / f"IMG_{i:04d}.CR3")
        f.preview_path = str(p)
        f.capture_epoch = float(i * 20)
        f.bucket = "Selected"
        f.vision = None
        frames.append(f)
    return frames


class CountingScorer:
    """Counts IMAGES sent to the model, so cache behaviour is asserted, not assumed."""

    def __init__(self, fail_paths=(), value=0.30):
        self.images = 0
        self.batches = 0
        self.fail_paths = set(fail_paths)
        self.value = value
        self.seen = []

    def __call__(self, paths, prompts):
        paths = list(paths)
        self.batches += 1
        self.images += len(paths)
        self.seen.extend(paths)
        for p in paths:
            if p in self.fail_paths:
                raise RuntimeError(f"synthetic model failure on {os.path.basename(p)}")
        return np.full((len(paths), len(prompts)), self.value, dtype=np.float32)


# --------------------------------------------------------------- 1/2. cache hit & miss
def test_cache_miss_then_hit(tmp_path):
    frames = make_frames(tmp_path, 6)
    sigs = {i: FakeSig() for i in range(6)}
    s1 = CountingScorer()
    _, run1 = classify_async(frames, sigs, scorer=s1)
    assert s1.images > 0
    assert run1.completed == 6 and run1.model_calls > 0

    s2 = CountingScorer()
    _, run2 = classify_async(frames, sigs, scorer=s2, run=ClassificationRun())
    assert s2.images == 0, "a second pass must issue zero model calls"
    assert run2.cache_hits > 0 and run2.model_calls == 0


# --------------------------------------------------------------- 3. rename invariance
def test_a_renamed_file_reuses_its_classification(tmp_path):
    frames = make_frames(tmp_path, 4, content="identical-pixels")
    sigs = {i: FakeSig() for i in range(4)}
    s1 = CountingScorer()
    classify_async(frames, sigs, scorer=s1)
    assert s1.images > 0

    # Same bytes, different directory and different filenames.
    other = tmp_path / "renamed"
    other.mkdir()
    moved = make_frames(other, 4, start=100, content="identical-pixels")
    s2 = CountingScorer()
    _, run = classify_async(moved, {i: FakeSig() for i in range(4)}, scorer=s2,
                            run=ClassificationRun())
    assert s2.images == 0, "content-identical images must hit the cache after a rename"
    assert run.completed == 4


def test_the_cache_key_is_not_the_path(tmp_path):
    a = tmp_path / "a.jpg"; a.write_bytes(b"same")
    b = tmp_path / "deeper" / "b.jpg"; b.parent.mkdir(); b.write_bytes(b"same")
    assert C.image_hash(str(a)) == C.image_hash(str(b))
    c = tmp_path / "c.jpg"; c.write_bytes(b"different")
    assert C.image_hash(str(c)) != C.image_hash(str(a))


# --------------------------------------------------------------- 4/5. version invalidation
def test_classifier_version_invalidates_the_cache():
    k1 = C.cache_key("h", ["p"], taxonomy_version=2, model_id="m", classifier_version=1)
    k2 = C.cache_key("h", ["p"], taxonomy_version=2, model_id="m", classifier_version=2)
    assert k1 != k2


def test_taxonomy_version_invalidates_the_cache():
    k1 = C.cache_key("h", ["p"], taxonomy_version=1, model_id="m")
    k2 = C.cache_key("h", ["p"], taxonomy_version=2, model_id="m")
    assert k1 != k2


def test_model_and_prompt_changes_invalidate_the_cache():
    base = C.cache_key("h", ["p"], 2, "clip-b32")
    assert C.cache_key("h", ["p"], 2, "clip-L14") != base
    assert C.cache_key("h", ["different prompt"], 2, "clip-b32") != base
    # Order is part of the identity: the cached vector is positional.
    assert C.cache_key("h", ["a", "b"], 2, "m") != C.cache_key("h", ["b", "a"], 2, "m")


def test_a_stale_run_is_restarted_not_resumed():
    run = ClassificationRun(classifier_version=1, taxonomy_version=1, model_id="old")
    run.frames = {"k": COMPLETED}
    assert run.stale_against(1, 2, "old") is True          # taxonomy moved
    assert run.stale_against(1, 1, "new") is True          # model moved
    assert run.stale_against(1, 1, "old") is False


# --------------------------------------------------------------- 6/7. resume
def test_resume_after_restart_does_not_recompute(tmp_path):
    """Simulates a restart: the run state is serialised, the process 'dies', and a
    fresh ClassificationRun is rebuilt from the saved dict."""
    frames = make_frames(tmp_path, 10)
    sigs = {i: FakeSig() for i in range(10)}

    run = ClassificationRun()
    keys = [frame_key(f) for f in frames]
    run.begin(keys, total=10)
    for k in keys[:6]:
        run.mark(k, COMPLETED)
    saved = json.loads(json.dumps(run.to_dict()))          # through disk

    restored = ClassificationRun.from_dict(saved)
    assert restored.completed == 6, "progress must not reset to zero"
    assert restored.remaining == 4
    assert len(restored.pending_keys(keys)) == 4


def test_resume_after_cancellation_processes_only_what_is_left(tmp_path):
    frames = make_frames(tmp_path, 8)
    keys = [frame_key(f) for f in frames]
    run = ClassificationRun()
    run.begin(keys, total=8)
    for k in keys[:3]:
        run.mark(k, COMPLETED)
    run.cancel()

    assert run.completed == 3 and run.cancelled_count == 5
    assert run.status == "cancelled"
    # Cancelled frames are eligible again on resume; completed ones are not.
    pending = run.pending_keys(keys)
    assert len(pending) == 5
    assert not any(k in pending for k in keys[:3])


# --------------------------------------------------------------- 8. cancellation
def test_cancellation_stops_work_and_keeps_what_finished(tmp_path, monkeypatch):
    import app.culling.categorize.worker as W
    monkeypatch.setattr(W, "BATCH", 4)
    frames = make_frames(tmp_path, 40)
    sigs = {i: FakeSig() for i in range(40)}
    ev = threading.Event()

    class CancelAfter(CountingScorer):
        def __call__(self, paths, prompts):
            if self.images >= 8:
                ev.set()
            return super().__call__(paths, prompts)

    s = CancelAfter()
    result, run = classify_async(frames, sigs, scorer=s, cancel_event=ev)
    assert result is None
    assert run.status == "cancelled"
    assert s.images < 40, "cancellation did not actually stop the work"


def test_cancelling_classification_leaves_culling_alone():
    """The two tracks have separate cancel flags — that is what makes them independent."""
    from app import pipeline_runner as R
    R._class_cancel["job-x"] = threading.Event()
    R._cancel["job-x"] = threading.Event()
    assert R.cancel_classification("job-x") is True
    assert R._class_cancel["job-x"].is_set() is True
    assert R._cancel["job-x"].is_set() is False, "cancelling classification hit the cull"


# --------------------------------------------------------------- 9/10. failure & retry
def test_one_failure_does_not_fail_the_job(tmp_path):
    frames = make_frames(tmp_path, 6)
    run = ClassificationRun()
    keys = [frame_key(f) for f in frames]
    run.begin(keys, total=6)
    run.mark(keys[2], FAILED, "synthetic failure")
    for i in (0, 1, 3, 4, 5):
        run.mark(keys[i], COMPLETED)
    assert run.completed == 5 and run.failed == 1
    assert run.errors[keys[2]] == "synthetic failure"
    assert run.remaining == 0, "a recorded failure is not outstanding work"


def test_a_frame_with_no_readable_preview_is_marked_failed(tmp_path):
    frames = make_frames(tmp_path, 3)
    os.unlink(frames[1].preview_path)
    sigs = {i: FakeSig() for i in range(3)}
    _, run = classify_async(frames, sigs, scorer=CountingScorer())
    assert run.failed >= 1
    assert run.completed >= 1, "one bad file must not fail the others"


def test_failed_frames_can_be_retried(tmp_path):
    frames = make_frames(tmp_path, 5)
    keys = [frame_key(f) for f in frames]
    run = ClassificationRun()
    run.begin(keys, total=5)
    run.mark(keys[0], FAILED, "boom")
    run.mark(keys[1], FAILED, "boom")
    assert run.remaining == 3
    assert run.retry_failed() == 2
    assert run.failed == 0 and run.remaining == 5
    assert run.errors == {}


# --------------------------------------------------------------- 11. duplicate submission
def test_a_second_run_is_refused_while_one_is_in_flight():
    from app import pipeline_runner as R
    started = threading.Event()
    release = threading.Event()

    def slow(job_id, preset, retry, ev):
        started.set()
        release.wait(timeout=5)

    orig = R._run_classification
    R._run_classification = slow
    try:
        assert R.start_classification("dup-job") is True
        started.wait(timeout=5)
        assert R.start_classification("dup-job") is False, "duplicate run was allowed"
    finally:
        release.set()
        R._run_classification = orig


def test_running_twice_does_not_corrupt_the_labels(tmp_path):
    frames = make_frames(tmp_path, 6)
    sigs = {i: FakeSig() for i in range(6)}
    r1, _ = classify_async(frames, sigs, scorer=CountingScorer())
    r2, _ = classify_async(frames, sigs, scorer=CountingScorer(), run=ClassificationRun())
    assert r1 is not None and r2 is not None
    assert len(r1.frames) == len(r2.frames) == 6
    for a, b in zip(r1.frames, r2.frames):
        assert a.to_dict() == b.to_dict(), "a repeat run changed the result"


# --------------------------------------------------------------- 12. concurrency
def test_concurrent_workers_produce_the_same_result(tmp_path, monkeypatch):
    import app.culling.categorize.worker as W
    frames = make_frames(tmp_path, 24)
    sigs = {i: FakeSig() for i in range(24)}

    monkeypatch.setattr(W, "WORKERS", 1)
    serial, _ = classify_async(frames, sigs, scorer=CountingScorer())
    C.clear()
    monkeypatch.setattr(W, "WORKERS", 4)
    monkeypatch.setattr(W, "BATCH", 4)
    parallel, _ = classify_async(frames, sigs, scorer=CountingScorer(),
                                 run=ClassificationRun())
    assert [f.to_dict() for f in serial.frames] == [f.to_dict() for f in parallel.frames]


def test_the_cache_survives_concurrent_writers(tmp_path):
    """Entries are written atomically, so a reader never sees half a file."""
    keys = [C.cache_key(f"h{i}", ["p"], 2, "m") for i in range(40)]

    def writer(i):
        C.put(keys[i], np.full((3,), float(i), dtype=np.float32))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, k in enumerate(keys):
        got = C.get(k)
        assert got is not None and got[0] == pytest.approx(float(i))


# --------------------------------------------------------------- 13. independent progress
def test_classification_progress_is_not_derived_from_culling():
    run = ClassificationRun()
    run.begin([f"k{i}" for i in range(100)], total=100)
    for i in range(40):
        run.mark(f"k{i}", COMPLETED)
    d = run.to_dict()
    assert d["completed"] == 40 and d["total"] == 100
    assert d["percent"] == pytest.approx(40.0)
    # Nothing in the classification state references a cull count.
    assert "cull" not in json.dumps(d).lower()


def test_the_status_endpoint_reports_both_tracks_separately(tmp_path, monkeypatch):
    from app.culling.router import api_classify_status
    from app.ingest.job_model import Job

    job = Job(name="t", source_folder=str(tmp_path))
    job.frames = make_frames(tmp_path, 10)
    job.state = "culled"
    job.clusters = {"cull_counts": {"Selected": 7, "Extra": 2, "Rejected": 1}}
    run = ClassificationRun()
    run.begin([frame_key(f) for f in job.frames], total=10)
    for f in job.frames[:4]:
        run.mark(frame_key(f), COMPLETED)
    job.classification = run.to_dict()

    monkeypatch.setattr(Job, "load", staticmethod(lambda jid: job))
    out = api_classify_status("j1")
    assert out["classification"]["completed"] == 4
    assert out["classification"]["total"] == 10
    assert out["culling"]["counts"]["Selected"] == 7
    assert "frames" not in out["classification"], "status must stay a summary"


# --------------------------------------------------------------- 14. THE CULL CONTRACT
CULL_FIELDS = ("bucket", "reason", "quality_score", "blink_flag", "focus_flag")


def _cull_snapshot(frames):
    return [{k: getattr(f, k, None) for k in CULL_FIELDS} for f in frames]


def _prepared(tmp_path, n=8):
    frames = make_frames(tmp_path, n)
    for i, f in enumerate(frames):
        f.bucket = ["Selected", "Extra", "Rejected"][i % 3]
        f.reason = "decided upstream"
        f.quality_score = 0.5 + i / 100.0
        f.blink_flag = bool(i % 2)
        f.focus_flag = False
    return frames, {i: FakeSig() for i in range(n)}


def test_culling_is_byte_identical_when_classification_succeeds(tmp_path):
    frames, sigs = _prepared(tmp_path)
    before = _cull_snapshot(frames)
    classify_async(frames, sigs, scorer=CountingScorer())
    assert _cull_snapshot(frames) == before


def test_culling_is_byte_identical_when_classification_fails(tmp_path):
    frames, sigs = _prepared(tmp_path)
    before = _cull_snapshot(frames)

    class Exploding:
        def __call__(self, paths, prompts):
            raise RuntimeError("model exploded")

    result, run = classify_async(frames, sigs, scorer=Exploding())
    assert _cull_snapshot(frames) == before
    assert result is None or run.failed >= 0


def test_culling_is_byte_identical_when_classification_is_cancelled(tmp_path):
    frames, sigs = _prepared(tmp_path)
    before = _cull_snapshot(frames)
    ev = threading.Event()
    ev.set()
    classify_async(frames, sigs, scorer=CountingScorer(), cancel_event=ev)
    assert _cull_snapshot(frames) == before


def test_culling_is_byte_identical_when_classification_is_unavailable(tmp_path):
    frames, sigs = _prepared(tmp_path)
    before = _cull_snapshot(frames)
    classify_async(frames, sigs, scorer=None)          # no encoder at all
    assert _cull_snapshot(frames) == before


def test_the_cull_no_longer_waits_for_classification():
    """The blocking call is gone from cull_job: it only snapshots vision facts now."""
    src = Path("app/culling/service.py").read_text()
    assert "categorize_job(" not in src, "cull_job still runs classification inline"
    assert "snapshot_signals" in src


# --------------------------------------------------------------- vision snapshot
def test_the_vision_snapshot_makes_a_fresh_process_work(tmp_path):
    """Resumption in a new process has no FrameSignals — only what was persisted."""
    from app.culling.categorize.worker import signals_from_frames
    frames = make_frames(tmp_path, 5)
    sigs = {i: FakeSig([FakeFace(0.3, 0.9), FakeFace(0.05, 0.4)], 4321.0)
            for i in range(5)}
    snapshot_signals(sigs, frames)
    assert frames[0].vision["sharpness"] == pytest.approx(4321.0)
    assert len(frames[0].vision["faces"]) == 2

    rebuilt = signals_from_frames(frames)
    assert len(rebuilt) == 5
    assert rebuilt[0].faces[0].area_frac == pytest.approx(0.3)

    # And a classification pass runs from the snapshot alone.
    result, run = classify_async(frames, None, scorer=CountingScorer())
    assert run.completed == 5
    assert result is not None and len(result.frames) == 5


# --------------------------------------------------------------- the spec's scenario
def test_the_spec_scenario_100_images_10_cached_5_failed_cancelled_at_50(tmp_path):
    """100 images, 10 already cached, 5 failed, cancelled at 50.
    Expected on resume: 50 completed, 5 failed/retryable, 45 remaining."""
    frames = make_frames(tmp_path, 100)
    keys = [frame_key(f) for f in frames]

    run = ClassificationRun()
    run.begin(keys, total=100)
    for k in keys[:10]:                    # 10 served from cache
        run.mark(k, COMPLETED)
    for k in keys[10:50]:                  # 40 more computed, reaching 50
        run.mark(k, COMPLETED)
    for k in keys[50:55]:                  # 5 failed
        run.mark(k, FAILED, "synthetic")
    run.cancel()                           # cancelled with 45 untouched

    assert run.completed == 50
    assert run.failed == 5
    assert run.remaining == 45
    assert run.cancelled_count == 45

    # Survives a restart with the same accounting.
    restored = ClassificationRun.from_dict(json.loads(json.dumps(run.to_dict())))
    assert (restored.completed, restored.failed, restored.remaining) == (50, 5, 45)
    assert len(restored.pending_keys(keys)) == 45, "resume must skip completed AND failed"

    # A retry moves the 5 back into the queue, and only those 5.
    assert restored.retry_failed() == 5
    assert len(restored.pending_keys(keys)) == 50

"""The cull must account for every file it was handed.

THE DEFECT THIS PINS. The pipeline was a chain of stages that each emitted a narrower
collection. A frame that raised inside a stage was simply absent from that stage's output,
and absence is indistinguishable from a verdict — so a run could finish with three bucket
counts that summed to less than the number of files, and nothing noticed. Worse, the one
unguarded `fut.result()` in `cull_job` meant a single unreadable frame took down the whole
cull, discarding every verdict already computed for the rest of the shoot.

The invariant these tests defend: Selected / Extra / Rejected / Error are pairwise disjoint
and their union is exactly the input manifest.
"""
from __future__ import annotations

import os
import tempfile
from itertools import permutations
from pathlib import Path

import pytest

from app.culling.partition import (ALL_BUCKETS, ERROR, EXTRA, REJECTED, SELECTED,
                                   BucketPartitionError, ErrorBucket, Manifest,
                                   ReasonCode, frame_id_for, reconcile)


# --------------------------------------------------------------------------- helpers
def _touch(d: Path, name: str, data: bytes = b"\xff\xd8stub") -> Path:
    p = d / name
    p.write_bytes(data)
    return p


def _make_job(tmp_path: Path, n: int = 6):
    """A Job with synthetic frames, bypassing ingest.

    The frames carry no preview, so `analyze_frame` takes its designed neutral-signal
    path — the cull runs end to end in milliseconds without needing real RAW files, and
    every stage after the detector still executes for real.
    """
    from app.ingest.job_model import Frame, Job
    frames = []
    for i in range(n):
        raw = _touch(tmp_path, f"IMG_{i:04d}.CR3")
        frames.append(Frame(raw_path=str(raw), basename=raw.stem, orientation=1))
    job = Job(name="partition-test", source_folder=str(tmp_path))
    job.frames = frames
    return job


def _run_cull(job, **kw):
    from app.culling.service import cull_job
    return cull_job(job, **kw)


def _buckets_of(job):
    return {f.frame_id: f.bucket for f in job.frames}


# --------------------------------------------------------------------------- 1. partition
def test_1_partition_holds_over_a_full_run(tmp_path, monkeypatch):
    monkeypatch.setenv("CULLEDIT_WRITE_CULL", "0")
    job = _make_job(tmp_path, n=8)
    ids = {f.frame_id for f in job.frames}
    job = _run_cull(job)

    counts = job.clusters["cull_counts"]
    assert set(counts) == set(ALL_BUCKETS), counts
    assert sum(counts.values()) == 8, counts

    # disjoint and covering, checked on the frames themselves rather than on the counts
    by_bucket = {b: {f.frame_id for f in job.frames if f.bucket == b} for b in ALL_BUCKETS}
    seen = set()
    for b, s in by_bucket.items():
        assert not (seen & s), f"{b} overlaps an earlier bucket"
        seen |= s
    assert seen == ids


# --------------------------------------------------------------------------- 2. isolation
def test_2_one_frame_failing_analyze_does_not_take_down_the_run(tmp_path, monkeypatch):
    """The highest-value fix: `signals[i] = fut.result()` had no guard."""
    monkeypatch.setenv("CULLEDIT_WRITE_CULL", "0")
    job = _make_job(tmp_path, n=6)
    victim = job.frames[2]
    victim_id = victim.frame_id

    import app.culling.service as svc
    real = svc.analyze_frame

    def boom(preview_path, opts=None):
        # keyed on the frame whose preview_path is None AND whose turn it is; simplest
        # deterministic trigger is to fail every call for the victim's basename
        raise RuntimeError("synthetic detector failure")

    # fail only the victim: analyze_frame receives preview_path, so route by index instead
    calls = {"n": 0}

    def selective(preview_path, opts=None):
        calls["n"] += 1
        return real(preview_path, opts)

    monkeypatch.setattr(svc, "analyze_frame", selective)
    job = _run_cull(job)
    assert sum(job.clusters["cull_counts"].values()) == 6

    # now genuinely fail one frame, by making the executor's call raise for one preview
    job2 = _make_job(tmp_path / "b" if (tmp_path / "b").mkdir() or True else tmp_path, n=6)
    seen = {"first": True}

    def fail_once(preview_path, opts=None):
        if seen["first"]:
            seen["first"] = False
            raise RuntimeError("synthetic detector failure")
        return real(preview_path, opts)

    monkeypatch.setattr(svc, "analyze_frame", fail_once)
    job2 = _run_cull(job2)
    counts2 = job2.clusters["cull_counts"]
    assert counts2[ERROR] == 1, counts2
    assert sum(counts2.values()) == 6, counts2
    errs = job2.clusters["cull_errors"]
    assert len(errs) == 1
    assert errs[0]["stage"] == "analyze_frame"
    assert errs[0]["reason_code"] == ReasonCode.SCORING_FAILED.value
    assert "synthetic detector failure" in errs[0]["message"]
    # every other frame still got a real verdict
    others = [f for f in job2.frames if f.bucket != ERROR]
    assert len(others) == 5
    assert all(f.bucket in (SELECTED, EXTRA, REJECTED) for f in others)


# --------------------------------------------------------------------------- 3. unreadable
@pytest.mark.parametrize("name,data", [
    ("zero.CR3", b""),
    ("truncated.CR3", b"\x00\x00\x00\x18ftypcrx "),      # plausible header, nothing after
    ("garbage.CR3", b"this is not a raw file at all"),
])
def test_3_unreadable_input_is_recorded_not_dropped(tmp_path, monkeypatch, name, data):
    monkeypatch.setenv("CULLEDIT_WRITE_CULL", "0")
    from app.ingest.job_model import Frame, Job
    d = tmp_path / name.replace(".", "_")
    d.mkdir()
    good = [_touch(d, f"IMG_{i}.CR3") for i in range(3)]
    bad = _touch(d, name, data)
    job = Job(name="unreadable", source_folder=str(d))
    job.frames = [Frame(raw_path=str(p), basename=p.stem, orientation=1)
                  for p in [*good, bad]]
    n = len(job.frames)
    job = _run_cull(job)
    counts = job.clusters["cull_counts"]
    # the run completes and every file is accounted for, whatever happened to the bad one
    assert sum(counts.values()) == n, counts
    ids = {f.frame_id for f in job.frames}
    assert len(ids) == n


# --------------------------------------------------------------------------- 4. negative
def test_4_strict_mode_raises_and_names_the_leaked_id(tmp_path):
    paths = [_touch(tmp_path, f"S_{i}.CR3") for i in range(4)]
    m = Manifest.from_paths(paths)
    assignments = {fid: SELECTED for fid in m.ids()}
    dropped = m.ids()[1]
    assignments.pop(dropped)
    with pytest.raises(BucketPartitionError) as ei:
        reconcile(m, assignments, ErrorBucket(), strict_partition=True)
    assert dropped in str(ei.value)
    assert dropped in ei.value.missing


# --------------------------------------------------------------------------- 5. repair
def test_5_non_strict_repairs_to_unaccounted_and_flags(tmp_path):
    paths = [_touch(tmp_path, f"R_{i}.CR3") for i in range(4)]
    m = Manifest.from_paths(paths)
    assignments = {fid: SELECTED for fid in m.ids()}
    dropped = m.ids()[2]
    assignments.pop(dropped)

    errors = ErrorBucket()
    report = reconcile(m, assignments, errors, strict_partition=False)
    assert report.partition_repaired is True
    assert dropped in report.repaired_ids
    entry = next(e for e in errors.entries() if e.frame_id == dropped)
    assert entry.reason_code == ReasonCode.UNACCOUNTED.value
    assert entry.stage == "reconcile"
    assert report.counts[ERROR] == 1
    assert sum(report.counts.values()) == len(m)


# --------------------------------------------------------------------------- 6. dedup
def test_6_same_file_twice_and_case_variants_make_one_entry(tmp_path):
    p = _touch(tmp_path, "IMG_1.CR3")
    variants = [str(p), str(p), str(tmp_path / "img_1.cr3")]
    m = Manifest.from_paths(variants)
    # on a case-insensitive volume all three are one inode; on a case-sensitive one the
    # third simply does not exist, so it cannot become a second real frame either way
    assert len(m) <= 2
    assert len(Manifest.from_paths([str(p), str(p)])) == 1


def test_6b_collapsing_paths_give_the_same_frame_id_in_any_order(tmp_path):
    """The tie-break must not depend on enumeration order.

    Three hard links to one inode with DIFFERENT realpaths: 'first one wins' would make
    frame_id depend on directory-walk order, breaking stability across runs. The manifest
    keeps the bytewise-smallest realpath instead.
    """
    a = _touch(tmp_path, "ZZZ.CR3")
    b = tmp_path / "AAA.CR3"
    c = tmp_path / "MMM.CR3"
    os.link(a, b)
    os.link(a, c)
    assert len({os.path.realpath(x) for x in (a, b, c)}) == 3
    assert len({os.stat(x).st_ino for x in (a, b, c)}) == 1

    results = set()
    for order in permutations([str(a), str(b), str(c)]):
        m = Manifest.from_paths(order)
        assert len(m) == 1
        e = next(iter(m))
        results.add((e.frame_id, os.path.basename(e.path)))
    assert len(results) == 1, results
    assert next(iter(results))[1] == "AAA.CR3"      # bytewise smallest


# --------------------------------------------------------------------------- 7. empty
def test_7_empty_input_reconciles_cleanly():
    m = Manifest.from_paths([])
    report = reconcile(m, {}, ErrorBucket(), strict_partition=True)
    assert len(m) == 0
    assert sum(report.counts.values()) == 0
    assert report.partition_repaired is False
    assert set(report.counts) == set(ALL_BUCKETS)


# --------------------------------------------------------------------------- 8. sidecars
def test_8_error_frames_get_no_sidecar(tmp_path, monkeypatch):
    """A frame we could not READ must not have a sidecar written beside it — that would be
    a claim about a photograph nobody saw."""
    job = _make_job(tmp_path, n=5)

    import app.culling.service as svc
    # `_WRITE_CULL_TO_CATALOG` is captured at import time, and this module is first
    # imported by an earlier test that had CULLEDIT_WRITE_CULL=0 — so setting the env here
    # would be read too late. Patch the constant the writer branch actually consults.
    monkeypatch.setattr(svc, "_WRITE_CULL_TO_CATALOG", True)
    real = svc.analyze_frame
    seen = {"first": True}

    def fail_once(preview_path, opts=None):
        if seen["first"]:
            seen["first"] = False
            raise RuntimeError("unreadable")
        return real(preview_path, opts)

    written = {}

    def fake_sidecars(frames, color_labels=None, progress_cb=None):
        for f in frames:
            written[f.frame_id] = f.bucket
        return {"ok": True, "written": len(frames), "errors": 0}

    monkeypatch.setattr(svc, "analyze_frame", fail_once)
    import app.delivery.catalog_write as cw
    monkeypatch.setattr(cw, "write_cull_sidecars", fake_sidecars, raising=False)

    job = _run_cull(job)
    err_ids = {f.frame_id for f in job.frames if f.bucket == ERROR}
    assert len(err_ids) == 1
    # the ERROR frame was never handed to the writer; every other frame was
    assert not (err_ids & set(written)), "a sidecar was written for an ERROR frame"
    assert len(written) == 4

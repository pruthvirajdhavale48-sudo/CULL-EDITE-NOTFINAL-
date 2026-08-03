"""job.save() from several threads must never publish a corrupt JSON.

Regression: save() used a FIXED tmp name ("{id}.json.tmp"). Ingest, culling and
delivery all save the same job from different threads, so two saves interleaved
inside that one file and replace() published the mess. It corrupted a real
7,629-frame job ("Extra data: line 320474"), losing the whole cull.
"""
import json
import threading

from app.ingest.job_model import Frame, Job


def _job(tmp_path, monkeypatch, n_frames):
    monkeypatch.setattr("app.ingest.job_model.JOBS_DIR", tmp_path)
    j = Job(name="t", source_folder=str(tmp_path))
    j.frames = [Frame(raw_path=f"/x/{i}.CR3", basename=str(i), orientation=1)
                for i in range(n_frames)]
    return j


def test_concurrent_saves_never_corrupt_the_job(tmp_path, monkeypatch):
    job = _job(tmp_path, monkeypatch, 400)
    errors = []

    def hammer(bucket):
        try:
            for _ in range(12):
                for f in job.frames:
                    f.bucket = bucket
                job.save()
        except Exception as e:            # noqa: BLE001 — surfaced via `errors`
            errors.append(e)

    threads = [threading.Thread(target=hammer, args=(b,))
               for b in ("Selected", "Extra", "Rejected", "Selected")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    # The published file must be parseable and complete — this is what broke.
    d = json.loads(job.path.read_text())
    assert len(d["frames"]) == 400
    assert Job.load(job.id).frames[0].bucket in ("Selected", "Extra", "Rejected")


def test_no_tmp_files_are_left_behind(tmp_path, monkeypatch):
    """A unique tmp name per save must not litter the jobs dir."""
    job = _job(tmp_path, monkeypatch, 10)
    for _ in range(5):
        job.save()
    assert list(tmp_path.glob("*.tmp")) == []

"""Background pipeline runner — runs long imports/culls off the request thread.

Two entry points:
  start_ingest  — read EXIF + previews + cluster (thumbnails stream to the UI).
  start_culling — auto-assign three buckets (ingesting first if needed).

The Electron UI polls GET /jobs/{id} for `progress`, `state`, `counts`, and the
growing `frames` list, so a 4,000-frame wedding shows a live thumbnail wall and
progress bar instead of a frozen request.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Optional

from .culling.service import cull_job
from .delivery.service import deliver_job
from .ingest.job_model import Job, JobState
from .ingest.service import ingest_job

log = logging.getLogger("cullandedit.runner")

_threads: Dict[str, threading.Thread] = {}
_cancel: Dict[str, threading.Event] = {}
_lock = threading.Lock()


class CancelledError(Exception):
    """Raised out of the progress callback when a run has been asked to cancel."""


def is_running(job_id: str) -> bool:
    t = _threads.get(job_id)
    return bool(t and t.is_alive())


def request_cancel(job_id: str) -> bool:
    """Ask a running job to stop at its next progress checkpoint. True if it was running."""
    if not is_running(job_id):
        return False
    ev = _cancel.get(job_id)
    if ev is not None:
        ev.set()
    return True


def _spawn(job_id: str, target: Callable) -> bool:
    with _lock:
        if is_running(job_id):
            return False
        _cancel[job_id] = threading.Event()          # fresh cancel flag for this run
        t = threading.Thread(target=target, daemon=True)
        _threads[job_id] = t
        t.start()
        return True


def start_ingest(job_id: str) -> bool:
    return _spawn(job_id, lambda: _run(job_id, cull=False, cap=None))


def start_culling(job_id: str, delivery_cap: Optional[int],
                  options: Optional[dict] = None) -> bool:
    return _spawn(job_id, lambda: _run(job_id, cull=True, cap=delivery_cap,
                                       options=options))


def start_delivery(job_id: str, out_dir: Optional[str], options: dict) -> bool:
    return _spawn(job_id, lambda: _run_delivery(job_id, out_dir, options))


def _run_delivery(job_id: str, out_dir: Optional[str], options: dict) -> None:
    try:
        job = Job.load(job_id)
    except Exception as e:  # pragma: no cover
        log.error("runner: cannot load job %s: %s", job_id, e)
        return
    # Persist delivery progress often (0.2s) so the UI's poll actually observes
    # the bar moving between the start and the fast final write.
    prog = _progress_saver(job, min_interval=0.2, cancel_ev=_cancel.get(job_id))
    try:
        prog("deliver", 0, len(job.frames), "Applying edits…")
        job.save()
        deliver_job(job, out_dir=out_dir, options=options, progress_cb=prog)
        job.progress = {"stage": "delivered", "done": 1, "total": 1,
                        "message": "Edits written", "delivered": job.clusters.get("delivered", 0),
                        "catalog": job.clusters.get("catalog")}
        job.save()
        log.info("runner: job %s delivery complete", job_id)
    except CancelledError:
        _mark_cancelled(job, "delivery")
    except Exception as e:  # pragma: no cover - defensive
        log.exception("runner: job %s delivery failed", job_id)
        job.errors.append(str(e))
        job.state = JobState.ERROR.value
        job.progress = {"stage": "error", "message": str(e)}
        job.save()
    finally:
        _cancel.pop(job_id, None)


def _progress_saver(job: Job, min_interval: float = 0.6,
                    cancel_ev: Optional[threading.Event] = None):
    last = [0.0]
    last_total = [None]
    last_stage = [None]

    def prog(stage: str, done: int, total: int, message: str = "") -> None:
        # Cooperative cancellation: the pipeline reports progress frequently, so raising here
        # stops it at the next chunk boundary without leaving a half-written job.
        if cancel_ev is not None and cancel_ev.is_set():
            raise CancelledError()
        job.progress = {"stage": stage, "done": done, "total": total, "message": message}
        now = time.time()
        # A change of TOTAL or STAGE is never throttled — those are the updates the UI
        # needs to stop saying "starting…" and draw a real bar.
        #
        # This is what made import look hung. The runner opens with total=0, then ingest
        # discovers the file count in ~50 ms and reports it — but that update landed
        # inside the 0.6 s window and neither escape hatch fired (`done >= total` is
        # `0 >= 2379`), so it was DROPPED. The next save was the first completed chunk,
        # ~10 s later on an external drive, and until then the UI polled a job.json that
        # still said total:0 and rendered 0% / "starting…". The count was known in 50 ms;
        # the photographer just couldn't see it.
        if (total != last_total[0] or stage != last_stage[0]
                or now - last[0] > min_interval
                or (total and done >= total)):
            last[0] = now
            last_total[0] = total
            last_stage[0] = stage
            job.save()

    return prog


def _run(job_id: str, cull: bool, cap: Optional[int],
         options: Optional[dict] = None) -> None:
    try:
        job = Job.load(job_id)
    except Exception as e:  # pragma: no cover
        log.error("runner: cannot load job %s: %s", job_id, e)
        return

    prog = _progress_saver(job, cancel_ev=_cancel.get(job_id))
    try:
        # Ingest only if not already done (frames present).
        if not job.frames:
            prog("ingest", 0, 0, "Preparing thumbnails…")
            job.save()
            ingest_job(job, progress_cb=prog)
            if job.state == JobState.ERROR.value:
                job.progress = {"stage": "error", "message": "; ".join(job.errors) or "Ingest failed"}
                job.save()
                return

        if cull:
            # Always a FRESH cull: clear any previous/manual buckets so re-running
            # re-analyses every frame instead of reading stale verdicts.
            for f in job.frames:
                f.bucket = None
            cull_job(job, delivery_cap=cap, progress_cb=prog, options=options)

        job.progress = {"stage": "done", "done": 1, "total": 1,
                        "message": "Culled" if cull else "Ready to review"}
        job.save()
        log.info("runner: job %s complete (cull=%s)", job_id, cull)
    except CancelledError:
        _mark_cancelled(job, "cull" if cull else "ingest")
    except Exception as e:  # pragma: no cover - defensive
        log.exception("runner: job %s failed", job_id)
        job.errors.append(str(e))
        job.state = JobState.ERROR.value
        job.progress = {"stage": "error", "message": str(e)}
        job.save()
    finally:
        _cancel.pop(job_id, None)                     # drop this run's cancel flag


def _mark_cancelled(job: Job, phase: str) -> None:
    """A user-cancelled run is not an error: keep any imported frames, drop back to a resting
    state so the job can simply be re-run, and clear the progress so the UI leaves the modal."""
    job.state = JobState.INGESTED.value if job.frames else JobState.CREATED.value
    job.progress = {"stage": "cancelled", "done": 0, "total": 0, "message": "Cancelled"}
    job.save()
    log.info("runner: job %s cancelled during %s", job.id, phase)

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
from pathlib import Path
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


# --------------------------------------------------------------------------- #
# CLASSIFICATION — a SECOND, independent background track.
#
# Deliberately keyed separately from the cull/ingest/delivery track, in its own
# `_class_threads` / `_class_cancel` maps. That is what "cancel classification without
# cancelling culling" means concretely: the two have different cancel flags and neither
# `is_running` answers for the other. It also lets classification start while the user
# is already reviewing, which is the whole point of the increment.
# --------------------------------------------------------------------------- #
_class_threads: Dict[str, threading.Thread] = {}
_class_cancel: Dict[str, threading.Event] = {}


def classification_running(job_id: str) -> bool:
    t = _class_threads.get(job_id)
    return bool(t and t.is_alive())


def cancel_classification(job_id: str) -> bool:
    """Ask classification to stop at its next batch boundary. Culling is untouched."""
    ev = _class_cancel.get(job_id)
    if ev is not None:
        ev.set()
        return True
    return False


def start_classification(job_id: str, preset: Optional[str] = None,
                         retry_failed: bool = False) -> bool:
    """Start or RESUME classification. Idempotent: a second call while one is already
    running is refused rather than producing a duplicate run.

    Refuses to start at all when classification is switched off for this project, so
    "off" costs nothing rather than spawning a thread that immediately exits.
    """
    from .culling.categorize.settings import enabled as _enabled
    if not _enabled(job_id):
        log.info("classification disabled for job %s — not starting", job_id)
        return False
    with _lock:
        if classification_running(job_id):
            return False
        ev = threading.Event()
        _class_cancel[job_id] = ev
        t = threading.Thread(target=lambda: _run_classification(job_id, preset,
                                                               retry_failed, ev),
                             daemon=True, name=f"classify-{job_id[:8]}")
        _class_threads[job_id] = t
        t.start()
        return True


def _run_classification(job_id: str, preset: Optional[str], retry_failed: bool,
                        cancel_event: threading.Event) -> None:
    from .culling.categorize import apply_labels, write_manifest
    from .culling.categorize.runstate import ClassificationRun
    from .culling.categorize.worker import classify_async
    from .config import JOBS_DIR

    try:
        job = Job.load(job_id)
    except Exception as e:                                  # pragma: no cover
        log.error("classification: cannot load job %s: %s", job_id, e)
        return

    run = ClassificationRun.from_dict(getattr(job, "classification", None))
    if retry_failed:
        n = run.retry_failed()
        log.info("classification: %d failed frame(s) queued for retry", n)

    last_save = [0.0]

    def on_state(r) -> None:
        # Persist often enough that a kill -9 loses seconds of work, not the run, and
        # rarely enough that a 5,000-frame job is not 5,000 JSON writes.
        now = time.time()
        if now - last_save[0] < 1.0 and r.status == "running":
            return
        last_save[0] = now
        job.classification = r.to_dict()
        try:
            job.save()
        except Exception as e:                              # pragma: no cover
            log.debug("classification state not saved (%s)", e)

    def progress_cb(stage, done, total, message):
        job.progress = {**(job.progress or {}), "classification": {
            "stage": stage, "processed": done, "total": total, "message": message}}

    # Manual corrections must survive a rerun (spec section 11: "future classification
    # logic should learn from corrections"). classify_async takes `manual` fresh every
    # call rather than reading job state itself, so it has to be rebuilt here from
    # whatever manifest is already on disk — keyed by frame index, matching this run's
    # `frames` order rather than the old manifest's, since a rerun can follow an ingest
    # that added or removed frames.
    manual_by_index: dict = {}
    prev = getattr(job, "categories", None) or {}
    if prev.get("frames"):
        manual_by_basename = {pf.get("basename"): pf.get("manual")
                              for pf in prev["frames"] if pf.get("manual")}
        for i, f in enumerate(job.frames):
            m = manual_by_basename.get(f.basename)
            if m:
                manual_by_index[i] = list(m)

    try:
        result, run = classify_async(job.frames, None, run=run, preset=preset,
                                     manual=manual_by_index or None,
                                     cancel_event=cancel_event,
                                     progress_cb=progress_cb, on_state=on_state,
                                     job_id=job_id)
    except Exception as e:
        log.exception("classification thread failed for %s (%s)", job_id, e)
        run.finish()
        result = None

    if result is not None:
        apply_labels(job.frames, result)
        job.categories = result.to_manifest()
        try:
            write_manifest(result, Path(JOBS_DIR) / str(job.id))
        except Exception as e:
            log.warning("categories.json not written for %s (%s)", job_id, e)

    job.classification = run.to_dict()
    try:
        job.save()
    except Exception as e:                                  # pragma: no cover
        log.error("classification: final save failed for %s (%s)", job_id, e)
    log.info("classification finished for %s: %s", job_id, run.status)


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
        prog("delivering", 0, len(job.frames), "Starting edit pipeline…")
        job.save()
        deliver_job(job, out_dir=out_dir, options=options, progress_cb=prog)
        job.progress = {"stage": "delivered", "processed": len(job.frames), "total": len(job.frames),
                        "current_label": "Edits complete", "started_at": job.progress.get("started_at", time.time()),
                        "state": "done"}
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


def _progress_saver(job: Job, min_interval: float = 0.2,
                    cancel_ev: Optional[threading.Event] = None):
    """Save progress with the new contract: {stage, processed, total, current_label, started_at, state}"""
    last = [0.0]
    last_total = [None]
    last_stage = [None]
    last_processed = [None]
    started_at = time.time()

    def prog(stage: str, done: int, total: int, message: str = "") -> None:
        # Cooperative cancellation: the pipeline reports progress frequently, so raising here
        # stops it at the next chunk boundary without leaving a half-written job.
        if cancel_ev is not None and cancel_ev.is_set():
            raise CancelledError()
        
        # Update job progress with new contract
        job.progress = {
            "stage": stage,
            "processed": done,
            "total": total,
            "current_label": message,
            "started_at": job.progress.get("started_at", time.time()) if job.progress else time.time(),
            "state": "running"
        }
        
        now = time.time()
        # A change of TOTAL or STAGE is never throttled — those are the updates the UI
        # needs to stop saying "starting…" and draw a real bar.
        if (total != job.progress.get("total") or stage != job.progress.get("stage")
                or now - last[0] > 0.2
                or (total and done >= total)):
            last[0] = now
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
            prog("ingesting", 0, 0, "Preparing thumbnails…")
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

        # `processed`/`total` here used to be a fixed 1/1 "done" sentinel — it computed
        # a correct 100% (1/1), but the UI's "Photos Processed" stat card reads this same
        # `done`/`total` pair directly, so it showed "1 Photos Processed of 1,781" the
        # instant a job finished (1, not the real count) right next to a completion
        # banner correctly saying "1,781 photos analyzed" from frameCount instead. Real
        # counts here keep the same 100% (n/n) and fix that mismatch at the source.
        n = len(job.frames)
        job.progress = {"stage": "done", "processed": n, "total": n,
                        "current_label": "Culled" if cull else "Ready to review", "state": "done"}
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
    job.progress = {"stage": "cancelled", "processed": 0, "total": 0, "message": "Cancelled", "state": "cancelled"}
    job.save()
    log.info("runner: job %s cancelled during %s", job.id, phase)
"""FastAPI routes for Module 1 — jobs & ingestion."""
from __future__ import annotations

import logging
import hashlib
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .job_model import JOBS_DIR, Job
from .service import create_job, ingest_job
from .. import pipeline_runner
from ..config import SETTINGS

log = logging.getLogger("cullandedit.jobs")

router = APIRouter(prefix="/jobs", tags=["jobs"])

_BUCKETS = ("Selected", "Extra", "Rejected", "Unreviewed")


def _recount(job: Job) -> dict:
    counts = {"Selected": 0, "Extra": 0, "Rejected": 0, "Unreviewed": 0}
    for f in job.frames:
        counts[f.bucket if f.bucket in counts else "Unreviewed"] += 1
    job.clusters = {**job.clusters, "cull_counts": {k: counts[k] for k in ("Selected", "Extra", "Rejected")}}
    return counts


class CreateJobBody(BaseModel):
    name: str
    source_folder: str
    # Additional folders culled as ONE session with source_folder (a shoot split across
    # card folders). Omitted/empty = the single-folder behaviour, unchanged.
    extra_folders: Optional[List[str]] = None
    delivery_cap: Optional[int] = None
    catalog_path: Optional[str] = None
    kind: str = "cull"          # "cull" | "edit" — drives the History tab
    # Filters panel: {ratings:[0,3,5], labels:["Purple"], flags:["Unflagged"],
    #                 cameras:["Canon EOS R6"], formats:["RAW"]}
    filters: Optional[dict] = None
    # The run this job belongs to. One click of Edit/Cull creates a job per folder; they
    # all carry the same run_id so History shows the run, not the subfolders.
    run_id: Optional[str] = None
    run_label: Optional[str] = None
    # Which Lightroom colour label each bucket gets, e.g.
    # {"Selected": "Green", "Extra": "Yellow", "Rejected": "Red"}. "None" = no label.
    color_labels: Optional[dict] = None


@router.post("")
def api_create_job(body: CreateJobBody):
    job = create_job(body.name, body.source_folder, body.delivery_cap,
                     body.catalog_path, body.filters, body.kind,
                     body.run_id, body.run_label, body.extra_folders,
                     body.color_labels)
    return {"id": job.id, "state": job.state}


# States that mean "work was in flight". If the job is in one of these but no
# runner thread is alive, the app was closed or crashed mid-run — the History tab
# shows it as INTERRUPTED and offers to resume from where it stopped.
_ACTIVE_STATES = {"ingesting", "culling", "resolving_wb", "retouching", "delivering"}


@router.get("")
def api_list_jobs():
    """Every job, newest first. The raw list — used by the task dock and for debugging."""
    jobs = Job.list_all()
    for j in jobs:
        alive = pipeline_runner.is_running(j["id"])
        j["running"] = alive
        j["interrupted"] = (not alive) and j["state"] in _ACTIVE_STATES
    return jobs


@router.get("/runs")
def api_list_runs():
    """History as the photographer thinks of it: one row per RUN.

    One click of Edit or Cull on a catalog fans out into a backend job per subfolder, so
    History was listing twenty rows for one action and the run itself was nowhere to be
    seen. This folds them back together and names the row after the catalog.
    """
    runs = Job.list_runs()
    for r in runs:
        alive = any(pipeline_runner.is_running(i) for i in r["jobs"])
        r["running"] = alive
        r["interrupted"] = (not alive) and r["state"] in _ACTIVE_STATES
    return runs


@router.post("/{job_id}/resume")
def api_resume_job(job_id: str):
    """Continue a job that was interrupted (or just never finished).

    Picks up from whatever stage it stopped at, reusing the settings it was started
    with, so nothing already done is redone.
    """
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    if pipeline_runner.is_running(job_id):
        return {"id": job_id, "started": False, "already_running": True}

    # No frames yet -> ingest. Frames but no verdicts -> cull. Otherwise it's done.
    has_frames = len(job.frames) > 0
    has_buckets = any(f.bucket for f in job.frames)
    if not has_frames:
        started = pipeline_runner.start_ingest(job_id)
        stage = "ingest"
    elif job.kind == "cull" and not has_buckets:
        started = pipeline_runner.start_culling(job_id, job.delivery_cap, job.options)
        stage = "cull"
    else:
        return {"id": job_id, "started": False, "stage": "done",
                "message": "Nothing left to do — open it to review."}
    return {"id": job_id, "started": started, "stage": stage}


class ClearBody(BaseModel):
    # "cull" | "edit" | None. None clears everything — the UI always sends the tab the
    # photographer is actually looking at, so they can't wipe their culls while staring at
    # a list of edits.
    kind: Optional[str] = None


@router.post("/clear")
def api_clear_jobs(body: ClearBody = ClearBody()):
    """Empty the History list.

    Deletes the JOB RECORDS only — the photos, the catalogs and the edits already written
    into them are untouched. Anything still running is skipped rather than yanked out from
    under its worker, and reported back so the UI can say so.
    """
    deleted, skipped = 0, 0
    for j in Job.list_all():
        if body.kind and j["kind"] != body.kind:
            continue
        if pipeline_runner.is_running(j["id"]):
            skipped += 1
            continue
        p = JOBS_DIR / f"{j['id']}.json"
        if p.exists():
            p.unlink()
            deleted += 1
    log.info("Cleared history (kind=%s): %d deleted, %d still running and kept",
             body.kind or "all", deleted, skipped)
    return {"deleted": deleted, "skipped_running": skipped}


@router.delete("/{job_id}")
def api_delete_job(job_id: str):
    p = JOBS_DIR / f"{job_id}.json"
    if not p.exists():
        raise HTTPException(404, "job not found")
    if pipeline_runner.is_running(job_id):
        raise HTTPException(409, "job is running — cannot delete")
    p.unlink()
    return {"id": job_id, "deleted": True}


@router.get("/{job_id}")
def api_get_job(job_id: str):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id, "name": job.name, "state": job.state,
        "source_folder": job.source_folder, "clusters": job.clusters,
        # The review screen needs this to offer "Open in Lightroom" after a cull.
        "catalog_path": job.catalog_path,
        # ...and this, so the culling panel can SHOW an exact-number cap instead of
        # letting a stale one silently reshape the cull.
        "delivery_cap": job.delivery_cap,
        # The review screen tints its buckets with the SAME colours it writes to the
        # catalog, so the app never shows one colour and delivers another.
        "color_labels": job.color_labels,
        "frame_count": len(job.frames), "errors": job.errors,
        "progress": job.progress, "running": pipeline_runner.is_running(job.id),
        # Same "was work in flight but nothing is alive to finish it" check the History
        # tab already uses (api_list_jobs/api_list_runs) — this single-job endpoint just
        # never surfaced it, so a job left mid-cluster/mid-cull by a backend restart had
        # no signal the review screen could act on: not "created" (never re-kicked by
        # the old ingest-start check), frame_count > 0 (so the "no frames yet" resume
        # check missed it too) — permanently stuck with photos already loaded but no way
        # to finish grouping/culling them.
        "interrupted": (not pipeline_runner.is_running(job.id)) and job.state in _ACTIVE_STATES,
        "counts": job.clusters.get("cull_counts"),
        # Delivery-contract reminder surfaced to the UI (Module 1, rule 4).
        "delivery_note": (
            "Sidecars are written BEFORE import. Lightroom Classic does NOT "
            "re-read sidecars for already-cataloged photos — import this job fresh."
        ),
    }


@router.get("/{job_id}/frames")
def api_get_frames(job_id: str, limit: int = 500, offset: int = 0):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    window = job.frames[offset:offset + limit]
    return {"total": len(job.frames), "frames": [f.to_dict() for f in window]}


class StartCullingBody(BaseModel):
    delivery_cap: Optional[int] = None
    options: Optional[dict] = None


@router.post("/{job_id}/start-culling")
def api_start_culling(job_id: str, body: StartCullingBody = StartCullingBody()):
    """Kick off ingest+cull on a background thread. Poll GET /jobs/{id} for
    `progress`, `state`, and `counts`."""
    try:
        Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    started = pipeline_runner.start_culling(job_id, body.delivery_cap, body.options)
    return {"id": job_id, "started": started, "already_running": not started}


@router.post("/{job_id}/start-ingest")
def api_start_ingest(job_id: str):
    """Background ingest only (EXIF + previews + clustering). Thumbnails stream."""
    try:
        Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    started = pipeline_runner.start_ingest(job_id)
    return {"id": job_id, "started": started, "already_running": not started}


@router.post("/{job_id}/cancel")
def api_cancel_job(job_id: str):
    """Ask a running ingest/cull/deliver to stop at its next progress checkpoint. The job drops
    back to a resting state (imported thumbnails are kept) so it can simply be re-run."""
    try:
        Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    cancelled = pipeline_runner.request_cancel(job_id)
    return {"id": job_id, "cancelling": cancelled, "was_running": cancelled}


class BucketBody(BaseModel):
    bucket: str


@router.post("/{job_id}/frames/{basename}/bucket")
def api_set_bucket(job_id: str, basename: str, body: BucketBody):
    """Manual review verdict for one frame (Keep/Extra/Reject/Unreviewed)."""
    if body.bucket not in _BUCKETS:
        raise HTTPException(400, f"bucket must be one of {_BUCKETS}")
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    # uid first: `basename` is ambiguous when a camera's counter wraps, and taking the
    # first match meant marking a photo other than the one on screen.
    frame = next((f for f in job.frames if f.uid == basename), None)
    if frame is None:
        frame = next((f for f in job.frames if f.basename == basename), None)
    if frame is None:
        raise HTTPException(404, "frame not found")
    frame.bucket = None if body.bucket == "Unreviewed" else body.bucket
    frame.reason = None if frame.bucket is None else "Marked by you"
    counts = _recount(job)
    job.save()
    return {"basename": basename, "bucket": frame.bucket, "counts": counts}


# Cache {job_id: (mtime, {basename: preview_path})} so serving thumbnails for a
# 1000+ frame job doesn't re-parse the whole job JSON on every request.
_preview_index: dict = {}


def _preview_meta(job_id: str, key: str):
    """Return (preview_path, orientation) for a frame, cached by job mtime.

    `key` is a frame uid, or a basename for older links. The index is keyed by BOTH:
    keying it by basename alone collapsed the 1,122 duplicate basenames in a real job
    (last one wins), so the loupe could show a different photo than the one selected.
    """
    jp = Job(id=job_id).path
    if not jp.exists():
        return None, 1
    mtime = jp.stat().st_mtime
    cached = _preview_index.get(job_id)
    if not cached or cached[0] != mtime:
        job = Job.load(job_id)
        idx = {}
        for f in job.frames:
            meta = (f.preview_path, f.orientation or 1)
            idx[f.uid] = meta
            idx.setdefault(f.basename, meta)   # first match, only as a fallback
        _preview_index[job_id] = (mtime, idx)
        cached = _preview_index[job_id]
    return cached[1].get(key, (None, 1))


def _apply_orientation(im, orientation: int):
    """Rotate a PIL image upright per the CR3's EXIF orientation tag."""
    from PIL import Image
    if orientation == 3:
        return im.transpose(Image.ROTATE_180)
    if orientation == 6:              # rotated 90° CW by camera -> undo
        return im.transpose(Image.ROTATE_270)
    if orientation == 8:              # rotated 90° CCW by camera -> undo
        return im.transpose(Image.ROTATE_90)
    return im


@router.get("/{job_id}/frames/{basename}/preview")
def api_frame_preview(job_id: str, basename: str, w: Optional[int] = None):
    """Serve a frame's embedded preview, auto-rotated upright. `w` = thumbnail width."""
    pp, orientation = _preview_meta(job_id, basename)
    if not pp or not Path(pp).exists():
        raise HTTPException(404, "preview not available")
    src = Path(pp)
    # Upright, already-oriented preview cannot be served raw unless orientation==1.
    if not w and orientation in (1, None):
        return FileResponse(src, media_type="image/jpeg")
    w = max(64, min(2000, int(w))) if w else 1600
    thumbs = src.parent.parent / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    # Keyed by the SOURCE preview, not the basename — duplicate basenames otherwise
    # share one cache file and get served each other's photo.
    tag = hashlib.md5(str(src).encode("utf-8")).hexdigest()[:12]
    dest = thumbs / f"{tag}_{w}_o{orientation}.jpg"
    if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
        try:
            from PIL import Image
            with Image.open(src) as im:
                im = _apply_orientation(im.convert("RGB"), orientation or 1)
                im.thumbnail((w, w * 2))
                im.save(dest, "JPEG", quality=84)
        except Exception:
            return FileResponse(src, media_type="image/jpeg")
    return FileResponse(dest, media_type="image/jpeg")


@router.post("/{job_id}/ingest")
def api_ingest(job_id: str, extract_previews: bool = True):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    job = ingest_job(job, extract_previews=extract_previews)
    return {
        "id": job.id, "state": job.state,
        "frame_count": len(job.frames), "clusters": job.clusters,
        "errors": job.errors,
    }

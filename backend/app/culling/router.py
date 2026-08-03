"""FastAPI routes for Module 2 — culling."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..ingest.job_model import Job
from .service import cull_job

router = APIRouter(prefix="/jobs", tags=["culling"])


class CullBody(BaseModel):
    delivery_cap: Optional[int] = None
    # Detection settings chosen in the Cull Settings panel
    options: Optional[dict] = None


@router.post("/{job_id}/cull")
def api_cull(job_id: str, body: CullBody = CullBody()):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    job = cull_job(job, delivery_cap=body.delivery_cap, options=body.options)
    return {
        "id": job.id, "state": job.state,
        "counts": job.clusters.get("cull_counts"),
        "errors": job.errors,
    }


@router.post("/{job_id}/write-catalog")
def api_write_catalog(job_id: str):
    """Re-save an ALREADY-CULLED job's verdicts to where they belong — WITHOUT re-culling.

    The cull writes flag/stars/label into the source catalog automatically, but it is REFUSED
    when Lightroom has that catalog open (writing under it would be overwritten on LrC's next
    save). This lets the photographer retry the save after closing Lightroom — instant, since
    the verdicts already exist. Catalog jobs write to the .lrcat; folder jobs (re)write XMP
    sidecars next to the RAWs.
    """
    from ..delivery.catalog_write import write_cull_to_catalog, write_cull_sidecars
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    if not any(getattr(f, "bucket", None) for f in job.frames):
        raise HTTPException(409, "job has no cull verdicts yet — run a cull first")
    catalog = getattr(job, "catalog_path", None)
    if catalog:
        report = write_cull_to_catalog(catalog, job.frames, color_labels=job.color_labels)
    else:
        report = write_cull_sidecars(job.frames, color_labels=job.color_labels)
    job.clusters = {**job.clusters, "cull_write": report}
    job.save()
    return report

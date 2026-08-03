"""FastAPI routes for Module 6 — delivery."""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..ingest.job_model import Job
from .service import deliver_job

router = APIRouter(prefix="/jobs", tags=["delivery"])


class DeliverBody(BaseModel):
    out_dir: Optional[str] = None
    groups: Optional[List[str]] = None      # which adjustment groups to apply
    preset_id: Optional[str] = None
    straighten: bool = False
    # Tunables from the AI Straightening settings panel (confidence threshold, max
    # rotation, auto-crop, subject protection, scene priorities). See
    # app.straighten.StraightenSettings — unknown keys are ignored, so the panel can
    # gain a control without a backend release.
    straighten_settings: Optional[dict] = None
    crop_ratio: Optional[str] = None
    crop_strength: Optional[str] = None
    color_profile: Optional[str] = None
    hide_history: bool = False
    masking: bool = False
    mask_intent: Optional[str] = None
    mask_intensity: Optional[str] = None
    mask_type: Optional[str] = None
    mask_auto: bool = True
    # AI Highlight Recovery: pull back blown skies/windows, with people cut out of the mask.
    highlight_recovery: bool = False
    write_catalog: bool = False
    catalog_path: Optional[str] = None
    catalog_backup: bool = True


def _options(body: DeliverBody) -> dict:
    return {
        "groups": body.groups, "preset_id": body.preset_id, "straighten": body.straighten,
        "straighten_settings": body.straighten_settings,
        "crop_ratio": body.crop_ratio, "crop_strength": body.crop_strength,
        "color_profile": body.color_profile, "hide_history": body.hide_history,
        "masking": body.masking, "mask_intent": body.mask_intent,
        "mask_intensity": body.mask_intensity, "mask_type": body.mask_type,
        "mask_auto": body.mask_auto,
        "highlight_recovery": body.highlight_recovery,
        "write_catalog": body.write_catalog, "catalog_path": body.catalog_path,
        "catalog_backup": body.catalog_backup,
    }


@router.post("/{job_id}/deliver")
def api_deliver(job_id: str, body: DeliverBody = DeliverBody()):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    job = deliver_job(job, out_dir=body.out_dir, options=_options(body))
    return {
        "id": job.id, "state": job.state,
        "delivered": job.clusters.get("delivered"),
        "report": job.clusters.get("report"),
        "delivery_note": (
            "Import this folder FRESH into Lightroom Classic. Sidecars are already "
            "written; LrC will not re-read them for already-cataloged photos."
        ),
    }


@router.post("/{job_id}/start-deliver")
def api_start_deliver(job_id: str, body: DeliverBody = DeliverBody()):
    """Kick off delivery in the background; the UI polls GET /jobs/{id} for
    `progress` (stage "deliver" → "delivered") so it can show a live bar."""
    from ..pipeline_runner import start_delivery
    try:
        Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    started = start_delivery(job_id, body.out_dir, _options(body))
    return {"id": job_id, "started": started}

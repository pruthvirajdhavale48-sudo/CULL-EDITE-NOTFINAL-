"""FastAPI routes for Module 4 — WB resolution."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..ingest.job_model import Job
from .resolver import resolve_job

router = APIRouter(prefix="/jobs", tags=["white-balance"])


class ResolveWbBody(BaseModel):
    # Opt-in: nudge clearly-cast faces back to natural skin (bounded ±200 K / ±5 tint).
    learned_scopes: Optional[dict[str, bool]] = None
    wb_skin: Optional[bool] = None
    # Legacy single-slider form (mapped onto indoor/outdoor by the resolver).
    wb_warmth: Optional[float] = None
    wb_scene: Optional[str] = None
    wb_warmth_indoor: Optional[float] = None
    wb_warmth_outdoor: Optional[float] = None
    wb_tint: Optional[float] = None
    adaptive_tint: Optional[bool] = None


@router.post("/{job_id}/resolve-wb")
def api_resolve_wb(job_id: str, body: ResolveWbBody = ResolveWbBody()):
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    opts = dict(job.options or {})
    for k in ("learned_scopes", "wb_skin", "wb_warmth", "wb_scene", "wb_warmth_indoor",
              "wb_warmth_outdoor", "wb_tint", "adaptive_tint"):
        v = getattr(body, k)
        if v is not None:
            opts[k] = v
    job.options = opts
    job = resolve_job(job)
    tiers: dict = {}
    for f in job.frames:
        tiers[f.wb_tier] = tiers.get(f.wb_tier, 0) + 1
    return {"id": job.id, "state": job.state, "tier_counts": tiers,
            "wb_skipped_no_anchor": (job.clusters or {}).get("wb_skipped_no_anchor", 0),
            "wb_warning": (job.clusters or {}).get("wb_warning")}


@router.post("/{job_id}/start-wb")
def api_start_wb(job_id: str, body: ResolveWbBody = ResolveWbBody()):
    from ..pipeline_runner import start_wb
    try:
        Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    options = {k: getattr(body, k) for k in ("learned_scopes", "wb_skin", "wb_warmth", "wb_scene", "wb_warmth_indoor",
              "wb_warmth_outdoor", "wb_tint", "adaptive_tint")
               if getattr(body, k) is not None}
    return {"id": job_id, "started": start_wb(job_id, options)}


# --- Step 10: WB debug overlay --------------------------------------------------------
# Read-only introspection into how each frame's white balance was decided: the RAW-neutral
# anchor, the model's delta + calibrated confidence + tier, the learned photographer-style
# offset, the final Temperature/Tint, and — when the AI declined — the reason. This is the
# "developer mode" the estimator spec asks for, and it turns every WB question ("too warm?
# offline? preset? style?") from a guess into a lookup. Changes no edit behaviour.
_WB_DEBUG_KEYS = (
    "wb_anchor_temp", "wb_anchor_tint", "wb_anchor_source",
    "wb_model_source", "wb_model_temp_delta", "wb_model_delta_clamped", "wb_model_tint_delta",
    "wb_model_confidence", "wb_tier",
    "wb_fallback_used", "wb_fallback_reason",
    "wb_scene", "wb_scene_confidence", "wb_scene_pre_temp", "wb_scene_pre_tint",
    "wb_style_applied", "wb_style_temp_a", "wb_style_offset_k",
    "final_resolved_temp", "final_resolved_tint", "final_temp_delta_from_as_shot",
    "wb_skip_reason",
    # Layer 3 per-photo pixel analysis
    "layer3_method", "layer3_temp_delta", "layer3_tint_delta", "layer3_skin_fraction",
    "layer3_before", "layer3_after",
    "l3_temp_delta_clamped", "l3_tint_delta_clamped",
    "l3_weight",
)


@router.get("/{job_id}/wb-debug")
def api_wb_debug(job_id: str, limit: int = 200):
    """Per-frame WB decision trail for a resolved job (most-recently-resolved values)."""
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    frames = []
    for f in job.frames[: max(0, limit)]:
        l3 = f.layer3 or {}
        row = {"basename": f.basename, "resolved_temp": f.resolved_temp,
               "resolved_tint": f.resolved_tint}
        row.update({k: l3.get(k) for k in _WB_DEBUG_KEYS if k in l3})
        frames.append(row)
    tiers: dict = {}
    for f in job.frames:
        tiers[f.wb_tier] = tiers.get(f.wb_tier, 0) + 1
    return {"id": job.id, "state": job.state, "n_frames": len(job.frames),
            "tier_counts": tiers,
            "wb_skipped_no_anchor": (job.clusters or {}).get("wb_skipped_no_anchor", 0),
            "wb_warning": (job.clusters or {}).get("wb_warning"),
            "frames": frames}

"""Aggregate workflow stats for the Home dashboard.

Derived from persisted jobs (no telemetry). 'Time saved' is a transparent
estimate: manual culling ~7s/frame and manual editing ~18s/frame of hand-work
that the pipeline removes.
"""
from __future__ import annotations

import json

from fastapi import APIRouter

from .config import JOBS_DIR

router = APIRouter(prefix="/summary", tags=["summary"])

_CULL_SECONDS = 7.0
_EDIT_SECONDS = 18.0


@router.get("")
def api_summary():
    """Distinct photos culled / edited across all jobs.

    Counted by (folder, filename) — NOT summed per job. Re-culling the same shoot
    five times is still one set of photos; the old code added them up every time and
    reported wildly inflated totals.
    """
    culled: set = set()
    edited: set = set()
    jobs = 0
    for p in JOBS_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        jobs += 1
        folder = d.get("source_folder") or ""
        state = d.get("state")
        for f in d.get("frames", []):
            key = (folder, f.get("basename"))
            if not key[1]:
                continue
            if f.get("bucket"):
                culled.add(key)
            # Edited = written to the catalog (an edit job that reached delivered)
            # or an XMP sidecar was produced.
            if f.get("sidecar_path") or (state == "delivered" and d.get("kind") == "edit"):
                edited.add(key)
    culled_n, edited_n = len(culled), len(edited)
    seconds = culled_n * _CULL_SECONDS + edited_n * _EDIT_SECONDS
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return {
        "photos_culled": culled_n,
        "photos_edited": edited_n,
        "jobs": jobs,
        "time_saved_seconds": seconds,
        "time_saved_label": f"{hours}h {minutes:02d}m",
    }

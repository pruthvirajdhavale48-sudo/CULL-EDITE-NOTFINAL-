"""Per-job debug JSON report (INVARIANT 6).

Every frame's resolver tier, WB deltas, Layer 3 corrections, cull bucket, and
confidence — the single artifact a photographer (or a support ticket) inspects
to understand exactly what the pipeline decided and why.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..ingest.job_model import Job


def build_report(job: Job) -> dict:
    frames = []
    for f in job.frames:
        as_shot = f.wb.color_temp_as_shot
        frames.append({
            "basename": f.basename,
            "cluster_id": f.cluster_id,
            "cull_bucket": f.bucket,
            "quality_score": f.quality_score,
            "blink_flag": f.blink_flag,
            "focus_flag": f.focus_flag,
            "duplicate_group": f.duplicate_group,
            "wb_tier": f.wb_tier,
            "as_shot_temp": as_shot,
            "resolved_temp": f.resolved_temp,
            "resolved_tint": f.resolved_tint,
            "resolved_exposure": f.resolved_exposure,
            "temp_delta_from_as_shot": (
                round(f.resolved_temp - as_shot, 1)
                if (f.resolved_temp is not None and as_shot is not None) else None
            ),
            "layer3": f.layer3,
            "develop": f.develop,
            "confidence": f.confidence,
            "sidecar_path": f.sidecar_path,
        })
    return {
        "job_id": job.id,
        "name": job.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_folder": job.source_folder,
        "counts": job.clusters.get("cull_counts"),
        "lighting_clusters": job.clusters.get("count"),
        # Step 9/transparency (resolver.py): how many frames AI White Balance declined to
        # touch because the originals were offline (no camera-neutral reading available) —
        # their existing "As Shot" WB was kept, not silently replaced with a guess. Surfaced
        # here so a support ticket / this report shows it without needing the wb-debug API.
        "wb_skipped_no_anchor": job.clusters.get("wb_skipped_no_anchor", 0),
        "wb_warning": job.clusters.get("wb_warning"),
        "frames": frames,
    }


def write_report(job: Job) -> Path:
    report = build_report(job)
    out = job.path.parent / f"{job.id}_debug_report.json"
    out.write_text(json.dumps(report, indent=2))
    return out

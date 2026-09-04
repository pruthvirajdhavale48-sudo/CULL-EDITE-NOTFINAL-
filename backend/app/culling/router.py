"""FastAPI routes for Module 2 — culling."""
from __future__ import annotations

from typing import Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from ..ingest.job_model import Job
from .service import cull_job
from .active_learning import record_correction, flush_learner, active_learning_stats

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


class CorrectionBody(BaseModel):
    basename: str
    bucket: str  # "Selected" | "Extra" | "Rejected"
    signals: dict  # FrameSignals serialized


@router.post("/{job_id}/frames/{basename}/correction")
def api_record_correction(job_id: str, basename: str, body: CorrectionBody):
    """Record a user correction for active learning.
    
    When a photographer manually changes a bucket during review, this endpoint
    captures the frame's signals and the desired bucket to update the personal
    preference model in real-time.
    """
    try:
        job = Job.load(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "job not found")
    
    # Find the frame by uid first, then basename
    frame = next((f for f in job.frames if f.uid == basename), None)
    if frame is None:
        frame = next((f for f in job.frames if f.basename == basename), None)
    if frame is None:
        raise HTTPException(404, "frame not found")
    
    # Reconstruct FrameSignals from the stored data
    from .detectors import FrameSignals, FaceObs
    sig = FrameSignals(
        quality_score=frame.quality_score or 0.5,
        blink_flag=frame.blink_flag or False,
        focus_flag=frame.focus_flag or False,
        # We don't store full FaceObs in the job, but we have the scalar signals
    )
    # Populate scalar signals that are stored on the frame
    for attr in ["phash", "exposure_ok", "composition", "expression", "n_faces",
                 "sharpness", "sharp_norm", "eye_score", "face_prominence", "tone",
                 "aesthetic", "iqa_score", "intent", "subject_sharpness",
                 "creative_intent", "creative_score", "background_separation", "embrace",
                 "moment", "moment_conf", "moment_weight", "moment_must_keep",
                 "v_blur", "v_composition", "v_pose", "v_subject", "v_face_quality",
                 "v_eye_open", "v_scene", "v_scene_conf", "v_event", "v_event_conf"]:
        if hasattr(frame, attr):
            setattr(sig, attr, getattr(frame, attr))
    
    record_correction(sig, body.bucket, frame.basename)
    return {"ok": True, "corrections_pending": active_learning_stats().get("corrections_pending", 0)}


@router.post("/{job_id}/active-learning/flush")
def api_flush_active_learning(job_id: str):
    """Force save the active learning model."""
    flush_learner()
    return {"ok": True, "stats": active_learning_stats()}


@router.get("/{job_id}/active-learning/stats")
def api_active_learning_stats(job_id: str):
    """Get active learning statistics."""
    return active_learning_stats()


# --------------------------------------------------------------------------- #
# Categorisation — read the labels, and flip bride/groom.
#
# The flip is the reason these live here rather than being folded into /cull: an
# assignment made from attire cues can land wrong, and the user must be able to
# correct it in one click. It re-resolves labels from state already on disk — no model
# is loaded, no image is read, and no sidecar is rewritten.
# --------------------------------------------------------------------------- #
@router.get("/{job_id}/categories")
def api_categories(job_id: str, event: Optional[str] = None,
                   subject: Optional[str] = None):
    """The job's category manifest, optionally filtered so the review UI can ask for
    one bucket of the taxonomy instead of the whole job."""
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /cull first")
    frames = manifest.get("frames", [])
    if event:
        frames = [f for f in frames if f.get("event") == event
                  or any(c.get("key") == event for c in f.get("categories", []))]
    if subject:
        frames = [f for f in frames if f.get("primary_subject") == subject
                  or any(c.get("key") == subject for c in f.get("categories", []))]
    return {**manifest, "frames": frames, "n_matched": len(frames)}


@router.get("/{job_id}/categories/taxonomy")
def api_taxonomy():
    """The taxonomy as loaded, so the UI builds its filters from the same data the
    classifier used rather than a hardcoded copy that can drift."""
    from .categorize.taxonomy import load
    tax = load()
    return {"version": tax.version, "source": tax.source,
            "presets": tax.presets, "default_preset": tax.default_preset,
            "thresholds": tax.thresholds,
            "events": {k: {"label": c.label, "floor": c.floor,
                           "scenes": {sk: {"label": sc.label, "floor": sc.floor,
                                           "subject": sc.subject}
                                      for sk, sc in c.scenes.items()}}
                       for k, c in tax.event.items()},
            "subjects": {k: {"label": c.label} for k, c in tax.subject.items()},
            "photo_types": {k: {"label": c.label} for k, c in tax.photo_type.items()}}


class CorrectionKeysBody(BaseModel):
    keys: list[str]   # the FULL desired manual category set for this frame


@router.post("/{job_id}/frames/{basename}/categories")
def api_correct_frame_categories(job_id: str, basename: str, body: CorrectionKeysBody):
    """One photo's manual category correction (spec sections 10-11).

    `keys` is the complete set the photographer wants on this frame — sending an empty
    list clears every manual override and falls back to the automatic labels; sending a
    key that isn't already present is how "manually add a photo to a category" happens;
    omitting a key that was there is how "remove a category assignment" happens. This
    mirrors `apply_manual`'s existing whole-axis-override design (used for bride/groom
    corrections) rather than inventing a second, add/remove-flavoured mechanism.

    ALWAYS wins over automatic classification, and is persisted so a later `/classify`
    rerun's `manual` map (built from `job.categories`) reapplies it rather than losing it.
    """
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /classify first")

    from .categorize import load_taxonomy
    from .categorize.manifest_io import result_from_manifest
    from .categorize.labels import apply_manual

    tax = load_taxonomy()
    result = result_from_manifest(manifest, tax)
    frame = next((fc for fc in result.frames if fc.basename == basename), None)
    if frame is None:
        raise HTTPException(404, "frame not in this job's classification manifest")

    apply_manual(frame, body.keys, tax)
    job.categories = result.to_manifest()
    job.save()
    return {"job_id": job_id, "basename": basename,
            "categories": frame.to_dict()["categories"], "manual": frame.manual}


class RenameCategoryBody(BaseModel):
    key: str
    name: str


@router.post("/{job_id}/categories/rename")
def api_rename_category(job_id: str, body: RenameCategoryBody):
    """Rename a category as it appears in THIS job only — never edits the shared
    taxonomy file, so it can't rename the category for every other project. Every
    existing label under that key is relabelled, and the name is remembered on the
    manifest so future reads (and a later /classify rerun) keep showing it."""
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /classify first")

    name = body.name.strip()
    if not name:
        raise HTTPException(422, "name cannot be empty")
    n = 0
    for f in manifest.get("frames", []):
        for c in f.get("categories", []):
            if c.get("key") == body.key:
                c["name"] = name
                n += 1
    renames = dict(manifest.get("label_renames") or {})
    renames[body.key] = name
    manifest["label_renames"] = renames
    manifest["collections"] = _recount_collections(manifest)
    job.categories = manifest
    job.save()
    return {"job_id": job_id, "key": body.key, "name": name, "relabelled": n,
            "collections": manifest["collections"]}


class MergeCategoriesBody(BaseModel):
    from_keys: list[str]
    into_key: str


@router.post("/{job_id}/categories/merge")
def api_merge_categories(job_id: str, body: MergeCategoriesBody):
    """Fold one or more categories into another, across every frame. A photo already in
    both keeps the higher confidence label rather than ending up with a duplicate."""
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /classify first")
    if body.into_key in body.from_keys:
        raise HTTPException(422, "into_key cannot be one of from_keys")

    from_set = set(body.from_keys)
    into_name = None
    for f in manifest.get("frames", []):
        cats = f.get("categories", [])
        into = next((c for c in cats if c.get("key") == body.into_key), None)
        moved = [c for c in cats if c.get("key") in from_set]
        if not moved:
            continue
        if into_name is None:
            into_name = (into or moved[0]).get("name")
        if into is None:
            best = max(moved, key=lambda c: c.get("confidence", 0))
            best["key"] = body.into_key
            best["name"] = into_name
            cats = [c for c in cats if c is best or c.get("key") not in from_set]
        else:
            into["confidence"] = max([into.get("confidence", 0)] + [m.get("confidence", 0) for m in moved])
            cats = [c for c in cats if c.get("key") not in from_set]
        f["categories"] = cats
        if f.get("event") in from_set:
            f["event"] = body.into_key
        if f.get("scene") in from_set:
            f["scene"] = body.into_key
        if f.get("primary_subject") in from_set:
            f["primary_subject"] = body.into_key

    manifest["collections"] = _recount_collections(manifest)
    job.categories = manifest
    job.save()
    return {"job_id": job_id, "into": body.into_key, "from": body.from_keys,
            "collections": manifest["collections"]}


def _recount_collections(manifest: dict) -> dict:
    counts: Dict[str, int] = {}
    for f in manifest.get("frames", []):
        for c in f.get("categories", []):
            name = c.get("name") or c.get("key")
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


@router.get("/{job_id}/categories/search")
def api_search_categories(job_id: str, q: str):
    """Attribute search over classification metadata (spec section 9): "bride haldi
    candid" requires ALL of bride/haldi/candid among a frame's labels, matched against
    the category name/key text — a plain, fast, deterministic filter, not a model call,
    so it costs nothing extra and never blocks on inference.
    """
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /classify first")

    tokens = [t for t in q.lower().replace("-", " ").split() if t]
    if not tokens:
        return {"job_id": job_id, "query": q, "matched": [], "n_matched": 0}

    matched = []
    for f in manifest.get("frames", []):
        haystack = " ".join(
            [c.get("name", "") for c in f.get("categories", [])]
            + [f.get("event") or "", f.get("scene") or "", f.get("primary_subject") or ""]
        ).lower()
        if all(tok in haystack for tok in tokens):
            matched.append(f.get("basename"))
    return {"job_id": job_id, "query": q, "matched": matched, "n_matched": len(matched)}


@router.post("/{job_id}/categories/swap-principals")
def api_swap_principals(job_id: str):
    """Flip bride/groom for the whole job. No re-inference, no sidecar rewrite."""
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    manifest = getattr(job, "categories", None)
    if not manifest:
        raise HTTPException(409, "job has not been categorised — run /cull first")

    from .categorize import load_taxonomy, swap_principals
    from .categorize.manifest_io import result_from_manifest

    result = result_from_manifest(manifest, load_taxonomy())
    swap_principals(result, job.frames)
    job.categories = result.to_manifest()
    job.save()
    return {"job_id": job_id, "bride_role": result.identity.bride_role,
            "groom_role": result.identity.groom_role,
            "collections": result.collection_counts()}


# --------------------------------------------------------------------------- #
# Classification lifecycle — start / resume / cancel / status / retry.
#
# A SECOND track, independent of the cull's. Cancelling classification leaves culling
# alone, and classification progress is reported from its own counters rather than
# derived from the cull's.
# --------------------------------------------------------------------------- #
class ClassifyBody(BaseModel):
    preset: Optional[str] = None
    retry_failed: bool = False


@router.post("/{job_id}/classify")
def api_classify_start(job_id: str, body: ClassifyBody = ClassifyBody()):
    """Start or RESUME classification in the background.

    Idempotent (spec section 9): if a run is already in flight this returns
    already_running rather than starting a second one over the same frames.
    """
    from .. import pipeline_runner
    try:
        Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    started = pipeline_runner.start_classification(job_id, body.preset, body.retry_failed)
    return {"job_id": job_id, "started": started,
            "already_running": not started}


@router.post("/{job_id}/classify/cancel")
def api_classify_cancel(job_id: str):
    """Cancel classification. Culling is untouched, and completed work is kept."""
    from .. import pipeline_runner
    asked = pipeline_runner.cancel_classification(job_id)
    return {"job_id": job_id, "cancelling": asked}


@router.get("/{job_id}/classify/status")
def api_classify_status(job_id: str):
    """Classification progress, reported independently of culling progress."""
    from .categorize.runstate import ClassificationRun
    from .. import pipeline_runner
    try:
        job = Job.load(job_id)
    except Exception as e:
        raise HTTPException(404, f"job not found: {e}")
    run = ClassificationRun.from_dict(getattr(job, "classification", None))
    d = run.to_dict()
    d.pop("frames", None)          # the per-image map is large; status is a summary
    cull = (job.clusters or {}).get("cull_counts") or {}
    return {"job_id": job_id, "running": pipeline_runner.classification_running(job_id),
            "classification": d,
            "culling": {"state": job.state, "counts": cull,
                        "total": len(job.frames)}}


@router.get("/{job_id}/classify/cache")
def api_classify_cache():
    from .categorize import cache
    return cache.stats()


# --------------------------------------------------------------------------- #
# Classification settings — global and per project.
#
# Extends the existing /jobs router rather than adding a service: these are per-project
# settings and the project IS the job. Validation is strict at this boundary (an unknown
# key or an unusable number is an error, not something to silently clamp), while the
# store still clamps on read so a hand-edited file can never break a run.
# --------------------------------------------------------------------------- #
# Its own prefix, and not by preference: `/jobs/{job_id}` is registered by the ingest
# router BEFORE this one, so any two-segment `/jobs/...` path is swallowed by it and
# answers "job not found". Measured, not assumed — the first version of these routes
# returned 404 for exactly that reason.
settings_router = APIRouter(prefix="/classification-settings", tags=["culling"])


class ClassifySettingsBody(BaseModel):
    # `extra="forbid"` is load-bearing, not tidiness: Pydantic's default is to DROP
    # unknown fields silently, so a typo'd key returned 200 and changed nothing. Section
    # 8 wants unknown keys rejected, and this is the project's own validation framework
    # doing it — FastAPI turns the violation into a 422 before the handler runs.
    model_config = ConfigDict(extra="forbid")

    enabled: Optional[float] = None
    min_confidence: Optional[float] = None
    min_visual: Optional[float] = None
    context_weight: Optional[float] = None
    person_prominence: Optional[float] = None

    def provided(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


@settings_router.get("")
def api_classify_settings_get():
    """Global settings, plus the metadata the UI needs to render the panel without
    keeping its own copy of the taxonomy."""
    from .categorize import settings as S
    return {"settings": S.snapshot(), "defaults": S.defaults(), **S.describe()}


@settings_router.put("")
def api_classify_settings_put(body: ClassifySettingsBody):
    from .categorize import settings as S
    try:
        return {"settings": S.save(body.provided())}
    except S.ValidationError as e:
        raise HTTPException(422, str(e))


@settings_router.post("/reset")
def api_classify_settings_reset():
    from .categorize import settings as S
    return {"settings": S.reset_global()}


@router.get("/{job_id}/classification-settings")
def api_project_settings_get(job_id: str):
    """The project's EFFECTIVE settings, plus which keys it actually overrode."""
    from .categorize import settings as S
    overrides = S.project_overrides(job_id)
    return {"job_id": job_id, "effective": S.effective(job_id),
            "overrides": overrides, "global": S.snapshot(),
            "using_global": not overrides}


@router.put("/{job_id}/classification-settings")
def api_project_settings_put(job_id: str, body: ClassifySettingsBody):
    """Override settings for THIS project only. The global settings are untouched."""
    from .categorize import settings as S
    try:
        eff = S.save_project(job_id, body.provided())
    except S.ValidationError as e:
        raise HTTPException(422, str(e))
    return {"job_id": job_id, "effective": eff,
            "overrides": S.project_overrides(job_id), "global": S.snapshot()}


@router.delete("/{job_id}/classification-settings")
def api_project_settings_reset(job_id: str):
    """Drop this project's overrides and fall back to the global settings."""
    from .categorize import settings as S
    return {"job_id": job_id, "effective": S.reset_project(job_id),
            "overrides": {}, "using_global": True}


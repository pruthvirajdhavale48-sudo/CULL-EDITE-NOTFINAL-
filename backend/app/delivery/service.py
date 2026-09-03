"""Delivery orchestration — write all sidecars BEFORE import, then the report.

Delivery contract (Module 1, rule 4 / Module 6): sidecars must exist before the
photographer imports the folder into Lightroom Classic, which does NOT re-read
sidecars for already-cataloged photos.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from ..ingest.job_model import Job, JobState
from ..presets import store as preset_store
from .report import write_report
from .xmp import write_sidecar
from ..wb import resolver as wb_resolver

log = logging.getLogger("cullandedit.delivery")


class ProgressContext:
    """Context manager for tracking delivery progress with the new contract."""
    
    def __init__(self, job: Job, progress_cb: Optional[Callable[[str, int, int, str], None]] = None):
        self.job = job
        self.progress_cb = progress_cb
        self.total = len(job.frames)
        self.processed = 0
        self.started_at = time.time()
        self.stage = "delivering"
        self._last_save = 0.0
        
        # Initialize progress contract
        self._update_contract()
        
    def _update_contract(self):
        """Update the job's progress contract."""
        self.job.progress = {
            "stage": self.stage,
            "processed": self.processed,
            "total": self.total,
            "current_label": getattr(self, 'current_label', None),
            "started_at": self.started_at,
            "state": "running"
        }
        self.job.save()
        
    def increment(self, label: Optional[str] = None):
        """Increment processed count and update contract."""
        self.processed += 1
        if label:
            self.current_label = label
        self._update_contract()
        
    def set_stage(self, stage: str, label: Optional[str] = None):
        self.stage = stage
        if label:
            self.current_label = label
        self.job.progress = {
            "stage": self.stage,
            "processed": self.processed,
            "total": len(self.job.frames),
            "current_label": getattr(self, 'current_label', None),
            "started_at": getattr(self, 'started_at', time.time()),
            "state": "running"
        }
        self.job.save()
        
    def complete(self):
        self.stage = "delivered"
        self.job.progress = {
            "stage": "delivered",
            "processed": len(self.job.frames),
            "total": len(self.job.frames),
            "current_label": "Edits complete",
            "started_at": getattr(self, 'started_at', time.time()),
            "state": "done"
        }
        self.job.save()


def deliver_job(job: Job, out_dir: Optional[str] = None, options: Optional[dict] = None,
                progress_cb: Optional[Callable[[str, int, int, str], None]] = None) -> Job:
    if not job.frames:
        job.errors.append("Cannot deliver: no frames")
        return job
    job.state = JobState.DELIVERING.value
    job.save()

    options = options or {}
    apply_groups = options.get("groups")            # None = apply all
    straighten = bool(options.get("straighten", False))
    crop_ratio = options.get("crop_ratio") or "Default"
    crop_strength = options.get("crop_strength") or "Aggressive"
    hide_history = bool(options.get("hide_history", False))
    masking = bool(options.get("masking", False))
    mask_intent = options.get("mask_intent") or "subject_brighten"
    mask_intensity = options.get("mask_intensity") or "medium"
    mask_type = options.get("mask_type") or "radial"
    mask_auto = bool(options.get("mask_auto", True))
    highlight_recovery = bool(options.get("highlight_recovery", False))
    # AI Profile: apply the model's learned look. Defaults to "on when no preset"
    # for backward compatibility, but the UI sends it explicitly so a preset and
    # the AI look can be combined (preset Look/profile + AI adjustments on top).
    ai_profile = options.get("ai_profile")
    # "AI Detects Darkness": fully automatic — always dark-detect, brighten the
    # subject, radial shape. Overrides intent/only-when-needed.
    if mask_type == "auto_dark":
        mask_auto = True
        mask_intent = "subject_brighten"
        mask_type = "radial"
    color_profile = options.get("color_profile")

    preset = None
    if options.get("preset_id"):
        preset = preset_store.get_preset(options["preset_id"])
        # Fall back to the preset's own detected camera profile.
        if preset and not color_profile:
            color_profile = preset.get("color_profile")

    total = len(job.frames)
    
    # Initialize progress context
    ctx = ProgressContext(job)
    ctx.total = len(job.frames)
    ctx.current_label = "Starting edit pipeline..."
    ctx._update_contract()

    # --- Layer-3 (subject region for masking, level angle + crop for straighten):
    # compute ONCE up front so BOTH the catalog write and the XMP fallback apply
    # them. (Previously this ran inside the XMP loop, which the catalog path skips
    # — so AI Cropping/Straightening silently never reached the catalog.)
    # --- AI Highlight Recovery: one parallel pass over every frame -----------------
    # Blown skies, windows and bright backgrounds get pulled back; the people are cut
    # out of the mask before it is even built, so skin, dresses and catchlights are left
    # exactly as shot. Only Exposure / Highlights / Whites move.
    if highlight_recovery:
        from ..highlights import Settings as HLSettings, recover_batch

        hl_settings = HLSettings.from_dict(options.get("highlight_settings")) \
            if hasattr(HLSettings, "from_dict") else HLSettings()
        paths = [f.preview_path for f in job.frames]

        def _hl_tick(n, total_n, _r):
            if progress_cb and (n % 25 == 0 or n == total):
                progress_cb("highlights", n, total_n, f"Recovering highlights… ({n}/{total_n})")

        results = recover_batch(paths, Settings=hl_settings, progress_cb=_hl_tick)
        touched = 0
        for f, r in zip(job.frames, results):
            if r.corrections:
                f.layer3 = {**(f.layer3 or {}), "highlight_corrections": r.corrections}
                touched += 1
            f.layer3 = {**(f.layer3 or {}), "highlights": r.as_dict()}
        log.info("Job %s highlight recovery: %d/%d frames recovered", job.id, touched, len(results))

    want_ratio = crop_ratio in ("1:1", "4:5", "16:9", "5:4", "9:16")
    if masking or straighten or want_ratio:
        if masking:
            from ..masking import subject_region, should_apply_mask
        from ..straighten import (StraightenSettings, aspect_crop, inscribed_crop,
                                  straighten_batch, STRENGTH_THRESHOLD)

        # --- Straightening: one parallel pass over every frame ------------------
        # A crop is ONLY ever the consequence of a rotation we decided to make. A frame
        # the engine declines to rotate keeps every pixel it was shot with — that split
        # is the whole point, and it's why the angles are resolved here, up front, and
        # the crop is derived from them below rather than being computed alongside.
        angles: dict = {}
        if straighten:
            _st_opts = options.get("straighten_settings") or {}
            st = StraightenSettings.from_dict(_st_opts)
            # The photographer's LEARNED habit becomes the default (Train AI ->
            # "Crop & Straightening"); anything they set explicitly in the Edit panel
            # still wins, via `skip`. No learned style = built-in defaults, unchanged.
            try:
                from ..training.crop_style import apply_to_settings as _apply_crop_style
                _applied_st = _apply_crop_style(straighten_settings=st,
                                                skip=set(_st_opts.keys()))
                if _applied_st:
                    log.info("straighten: applied learned style %s", _applied_st)
            except Exception as e:                   # noqa: BLE001 — never fail a run
                log.debug("learned straighten style unavailable (%s)", e)
            # Crop strength stays meaningful: it sets how small a *confident* tilt is
            # still worth correcting. The confidence gate is what rejects bad reads.
            st.min_rotation = STRENGTH_THRESHOLD.get(crop_strength, st.min_rotation)

            paths = [f.preview_path for f in job.frames]
            done = {"n": 0}

            def _tick(n, total_n, _r):
                done["n"] = n
                if progress_cb and (n % 25 == 0 or n == total):
                    progress_cb("straighten", n, total_n, f"Straightening… ({n}/{total_n})")

            results = straighten_batch(paths, st, progress_cb=_tick)
            applied = 0
            for f, r in zip(job.frames, results):
                angles[f.raw_path] = r.applied_rotation
                f.layer3 = {**(f.layer3 or {}), "straighten": r.as_dict()}
                if r.applied:
                    applied += 1
            log.info("Job %s straighten: rotated %d/%d frames (left %d as shot)",
                     job.id, applied, len(results), len(results) - applied)

        for f in job.frames:
            if masking:
                region = subject_region(f.preview_path)
                # Smart trigger: in auto mode, only mask when it actually helps
                # (e.g. a dark/backlit subject for Brighten Subject).
                if region and (not mask_auto or
                               should_apply_mask(f.preview_path, region, mask_intent)):
                    f.layer3 = {**(f.layer3 or {}), "mask_region": region}

            ang = angles.get(f.raw_path, 0.0)
            if want_ratio:
                # COMPOSITION-AWARE crop (upgrade). Instead of a dead-centre aspect crop,
                # the engine detects the subject once, generates many candidate crops,
                # hard-rejects any that cut a face/subject, scores the rest on wedding-aware
                # composition, and takes the best — or declines (failsafe) and keeps the
                # frame as shot when no crop is good enough. Falls back to the old centred
                # crop only if the engine can't run at all.
                from ..crop import best_crop, CropSettings
                from ..straighten import RATIOS
                wh = RATIOS.get(crop_ratio)
                rect = None
                if wh:
                    _cs_opts = options.get("crop_settings") or {}
                    cs = CropSettings.from_dict(_cs_opts)
                    try:
                        from ..training.crop_style import apply_to_settings as _acs
                        _acs(crop_settings=cs, skip=set(_cs_opts.keys()))
                    except Exception:                # noqa: BLE001
                        pass
                    cr = best_crop(f.preview_path, wh[0] / wh[1], orientation=1, settings=cs)
                    f.layer3 = {**(f.layer3 or {}), "crop_analysis": cr.as_dict()}
                    if cr.applied:
                        l, t, r, b = cr.rect
                        rect = {"top": t, "left": l, "bottom": b, "right": r,
                                "angle": ang or cr.angle}
                if rect is None and not (f.layer3 or {}).get("crop_analysis"):
                    # Engine unavailable (not merely declined) -> old centred behaviour.
                    rect = aspect_crop(f.preview_path, crop_ratio, f.orientation, ang)
                if rect:
                    f.layer3 = {**(f.layer3 or {}), "crop": rect}
            elif ang:
                # Straighten only → the MINIMAL crop that hides the corners the
                # rotation exposed, and nothing more. No rotation → no crop at all.
                aspect = 1.5
                try:
                    from PIL import Image
                    with Image.open(f.preview_path) as im:
                        aspect = im.size[0] / im.size[1]
                except Exception:
                    pass
                rect = inscribed_crop(ang, aspect)
                if rect:
                    f.layer3 = {**(f.layer3 or {}), "crop": rect}

    # --- Primary path: write develop settings straight into the catalog --------
    # LrC ignores XMP for cataloged photos, so this is what makes edits appear on
    # catalog open. When it succeeds we SKIP the XMP sidecars entirely: no .xmp
    # clutter next to the RAWs and no "metadata changed" (≡!) conflict badge.
    catalog_report = None
    catalog_ok = False
    catalog_path = options.get("catalog_path")
    if options.get("write_catalog") and catalog_path:
        from .catalog_write import write_to_catalog
        step_name = f"Preset: {preset['name']}" if preset and preset.get("name") else "CullAndEdit"
        # Default: apply AI look when no preset is chosen (legacy behavior).
        ai_on = ai_profile if ai_profile is not None else (preset is None)
        catalog_report = write_to_catalog(
            catalog_path, job.frames, apply_groups=apply_groups,
            preset=preset, color_profile=color_profile,
            make_backup=bool(options.get("catalog_backup", True)),
            # Forward the REAL callback. This used to be
            #     lambda n, total, msg: log.debug(...)
            # — three parameters, while write_to_catalog calls it with four
            # ("deliver", seen, total, message), the signature every other progress
            # callback in the app uses. So the very first progress tick raised
            # TypeError, the whole delivery aborted, and the job ended in `error`
            # having written nothing: "edits are not showing after opening catalog".
            # Forwarding also means the catalog write finally reports progress to the
            # UI instead of vanishing into a debug log.
            progress_cb=progress_cb,
            step_name=step_name, clear_history=hide_history,
            mask_intent=mask_intent, mask_intensity=mask_intensity, mask_type=mask_type,
            ai_profile=ai_on)
        catalog_ok = bool(catalog_report.get("ok") and catalog_report.get("updated", 0) > 0)
        log.info("Job %s catalog write: %s", job.id, catalog_report)

    # --- XMP sidecars: only when NOT already applied to the catalog ------------
    # (either the user chose sidecar delivery, or the catalog write failed and we
    # fall back so the edits aren't lost).
    target = Path(out_dir) if out_dir else None
    written = 0
    if not catalog_ok:
        # Resolve WB + tone corrections for all frames (required for sidecar delivery)
        wb_job = Job(id=f"wb_{job.id}", source_folder=job.source_folder, frames=job.frames)
        wb_resolver.resolve_job(wb_job)
        # Copy resolved values back to original frames
        for i, f in enumerate(job.frames):
            wb_frame = wb_job.frames[i]
            f.develop = wb_frame.develop
            f.auto_tone = wb_frame.auto_tone
            f.resolved_temp = wb_frame.resolved_temp
            f.resolved_tint = wb_frame.resolved_tint
            f.resolved_exposure = wb_frame.resolved_exposure

        for f in job.frames:
            # Per-image tone analysis is already baked into f.develop by resolver.
            # Do NOT override with fixed values - let per-image analysis drive highlights/whites.
            # Shadows/Blacks already have per-image analysis from shadow_black_predictor.
            # Categorisation keywords ride in this ONE write, from the classification
            # the cull pass already stored on the frame. `None` (categorisation off, or
            # a frame it could not place) simply adds no keywords.
            write_sidecar(f, target, apply_groups=apply_groups,
                          preset=preset, straighten=straighten,
                          color_profile=color_profile, hide_history=hide_history,
                          masking=masking, mask_intent=mask_intent,
                          mask_intensity=mask_intensity,
                          labels=getattr(f, "categories", None))
            written += 1
            if progress_cb:
                progress_cb("deliver", written, len(job.frames), f"Applying edits… ({written}/{len(job.frames)})")

    delivered = (catalog_report.get("updated", 0) if catalog_ok else written)
    report_path = write_report(job)
    job.state = JobState.DELIVERED.value
    job.clusters = {**job.clusters, "delivered": delivered, "report": str(report_path),
                    "catalog": catalog_report}
    job.save()
    log.info("Job %s delivered: catalog=%s sidecars=%d report=%s",
             job.id, catalog_ok, written, report_path.name)
    return job
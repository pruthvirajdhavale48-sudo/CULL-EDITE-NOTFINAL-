"""Culling orchestration — run detectors, group bursts, assign three buckets."""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np

from ..delivery.catalog_write import write_cull_to_catalog
from ..ingest.job_model import Job, JobState
from . import intent as intent_mod
from .classifier import classify
from .detectors import FrameSignals, analyze_frame
from .options import CullOptions
from .grouping import GroupConfig, group_frames
from .ranking_heads import score_in_category
from .scene import classify_scene

log = logging.getLogger("cullandedit.culling")

# The modular scene->head->creative-intent layer (Stages 1/3/4). It: (1) ranks each frame
# with its SCENE's head instead of the one global aesthetic formula, (2) groups only
# same-scene frames, (3) does not let a genuinely creative frame (silhouette/backlit/
# low-key/intentional motion) be rejected for softness.
#
# ON BY DEFAULT since 2026-07-18, after an A/B on 1,200 real photos scored against the
# photographer's OWN 5-star/picks (tools/ab_modular_cull.py): modular F1 0.820 vs legacy
# 0.808 — equal precision (0.796 vs 0.794), better recall (0.844 vs 0.823, +21 real keeps
# caught). The gain is on RECALL, the safe direction for a culler. Set the env to "0" to
# fall back to the legacy global formula.
_MODULAR_CULL = os.environ.get("CULLEDIT_MODULAR_CULL", "1") == "1"

# PERSONAL TASTE — the culler leans its best-of-burst pick toward the frames THIS photographer
# actually selects, learned from their catalog (models/culling/preference_personal.npz, trained
# by tools/train_preference.py on their 5-star picks). Applied as a RANKING nudge only — never a
# hard reject — so a keeper is never lost. Default ON when a personal model is present;
# CULLEDIT_CULL_PREF=0 disables, CULLEDIT_CULL_PREF_W sets the blend (0.30 = 30% taste).
_PREF_W = float(os.environ.get("CULLEDIT_CULL_PREF_W", "0.30"))


def _load_personal_pref():
    if os.environ.get("CULLEDIT_CULL_PREF", "1") in ("0", "false", ""):
        return None
    try:
        from ..config import MODELS_DIR
        from .preference import BlendedPreference, PreferenceModel
        p = MODELS_DIR / "culling" / "preference_personal.npz"
        if not p.exists():
            return None
        m = PreferenceModel.load(str(p))
        log.info("culling personal-taste model loaded (%d training frames)", m.n_samples)
        return BlendedPreference(global_model=None, personal_model=m, personal_weight=1.0)
    except Exception as e:  # noqa: BLE001
        log.warning("personal-taste model unavailable (%s)", e)
        return None


_PERSONAL_PREF = _load_personal_pref()

# STRICT colour-label override — the photographer's EXPLICIT keep/reject decision, which beats
# the model every time. Default: Blue = never select (Rejected), Purple = always select
# (Selected). Configurable per photographer's convention via env (comma-separated colour names).
_LABEL_REJECT = {x.strip().capitalize() for x in
                 os.environ.get("CULLEDIT_LABEL_REJECT", "Blue").split(",") if x.strip()}
_LABEL_SELECT = {x.strip().capitalize() for x in
                 os.environ.get("CULLEDIT_LABEL_SELECT", "Purple").split(",") if x.strip()}


def _read_color_labels(catalog_path) -> dict:
    """{basename -> colour-label name} from the catalog. These are the photographer's own
    explicit marks (Blue/Purple/…); read-only/immutable so it never disturbs the catalog."""
    if not catalog_path:
        return {}
    try:
        import sqlite3
        from pathlib import Path as _P
        uri = f"file:{_P(catalog_path).as_posix()}?immutable=1&mode=ro"
        con = sqlite3.connect(uri, uri=True)
        try:
            rows = con.execute(
                "SELECT lf.baseName, ai.colorLabels FROM Adobe_images ai "
                "JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile "
                "WHERE ai.colorLabels IS NOT NULL AND ai.colorLabels != ''").fetchall()
        finally:
            con.close()
        return {str(b): str(lbl).strip().capitalize() for b, lbl in rows if b and lbl}
    except Exception as e:                              # noqa: BLE001
        log.warning("could not read colour labels (%s)", e)
        return {}


# Map SigLIP2 scene labels (§10) → the score-engine scene-weight profiles (§6).
_SCENE_PROFILE = {
    "couple portrait": "couple", "bride": "portrait", "groom": "portrait",
    "detail shot": "detail", "ring exchange": "detail", "decor": "decor", "venue": "decor",
    "reception": "reception", "dance": "dance", "family": "group", "group": "group",
}


def _vision_fuse(sig) -> None:
    """§12 — fuse the enabled vision-module signals into the ranking score (scene-aware §6,
    confidence §7, event-aware §11). No-op when no vision signal is present, so a cull with the
    modules off is byte-identical."""
    vals = {"blur_score": sig.v_blur, "composition_score": sig.v_composition,
            "pose_score": sig.v_pose, "subject_score": sig.v_subject,
            "face_quality": sig.v_face_quality, "eye_open": sig.v_eye_open,
            "event_confidence": (sig.v_event_conf or None)}
    present = {k: v for k, v in vals.items() if v is not None}
    if not present:
        return
    try:
        from ranking import fuse_score
        scene = _SCENE_PROFILE.get((sig.v_scene or "").lower())
        conf = {k: c for k, c in (("scene_confidence", sig.v_scene_conf),
                                  ("event_confidence", sig.v_event_conf)) if c}
        r = fuse_score(existing_score=float(sig.aesthetic), scene=scene, confidences=conf, **present)
        sig.overall_score = r.overall_score
        sig.aesthetic = r.overall_score / 100.0        # the ranking now uses the fused 0-100 score
    except Exception:  # noqa: BLE001
        pass
# Write cull verdicts (flag/stars/label) back into the source catalog automatically.
# Off-switch exists because it OVERWRITES existing ratings and flags on culled photos.
_WRITE_CULL_TO_CATALOG = os.environ.get("CULLEDIT_WRITE_CULL", "1") == "1"
# A frame is protected from the blur reject only when the creative look is clear.
_CREATIVE_PROTECT_MIN = 0.6

WORKERS = int(os.environ.get("CULLEDIT_CULL_WORKERS", min(8, max(2, (os.cpu_count() or 4)))))

# Blur rejection. A frame is only treated as a focus FAILURE (-> Rejected) when it
# is drastically softer than comparable frames AND soft in absolute terms. Both
# must hold, so a sharp-but-low-contrast photo is never binned. Photographers care
# far more about losing a keeper than about a blurry frame slipping into Extra, so
# these are deliberately conservative.
SOFT_REL = float(os.environ.get("CULLEDIT_SOFT_REL", "0.30"))   # < 30% of its pool's median
SOFT_ABS = float(os.environ.get("CULLEDIT_SOFT_ABS", "700"))    # and genuinely soft on its own

# Fewest frames an intent pool needs before percentile-ranking inside it means anything.
# Under this the frames get a neutral 0.5 — ranking 2 detail shots against each other
# would declare one of them "the worst photo in the shoot" on a coin flip.
MIN_POOL = int(os.environ.get("CULLEDIT_MIN_INTENT_POOL", "8"))


def cull_job(job: Job, delivery_cap: Optional[int] = None, progress_cb=None,
             options: Optional[dict] = None) -> Job:
    if not job.frames:
        job.errors.append("Cannot cull: job has no ingested frames")
        return job

    job.state = JobState.CULLING.value
    job.save()

    opts = CullOptions.from_dict(options)
    if options:
        job.options = options      # so a crashed job resumes with the same settings
    log.info("Job %s cull settings: %s", job.id, opts)
    # 0 means "no cap", explicitly. It has to be expressible: None already means "fall
    # back to the job's cap", so without a sentinel a cap set once at job creation could
    # never be cleared from the culling panel. That is not hypothetical — a stale cap of
    # 2500 silently demoted 1,204 good singleton photos out of Selected on a 5,715-frame
    # shoot, and the panel gave no clue it was there.
    cap = delivery_cap if delivery_cap is not None else job.delivery_cap
    if cap is not None and cap <= 0:
        cap = None
    # Remember the choice, so a resume or re-cull uses what the photographer last picked.
    job.delivery_cap = cap

    # 1) detectors per frame (on previews) — parallel across cores (fast)
    total = len(job.frames)
    signals: Dict[int, FrameSignals] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(analyze_frame, f.preview_path, opts): i
                for i, f in enumerate(job.frames)}
        for fut in as_completed(futs):
            i = futs[fut]
            signals[i] = fut.result()
            done += 1
            if progress_cb and (done % 20 == 0 or done == total):
                progress_cb("cull", done, total, "Analyzing quality, faces & bursts")

    # 1b) Adaptive soft-focus rejection — the ONLY thing that can reject a frame
    # for blur, so it must never fire on a good photo.
    #
    # Two rules make it safe:
    #   * Compare LIKE WITH LIKE. `sharpness` is the FACE region when a face was
    #     found, else the WHOLE frame — completely different scales. Pooling them
    #     meant a sharp full-body shot (small face -> small crop -> low variance)
    #     was measured against tight head-shots and rejected as "misfocus".
    #     Each frame is now judged against its OWN pool.
    #   * Only genuinely unusable blur fails. A frame must fall below SOFT_REL of
    #     its pool's median AND below an absolute floor. Merely-soft frames are
    #     left to pass (they land in Extra at worst) — we never bin a keeper.
    face_pool = [signals[i].sharpness for i in range(total)
                 if signals[i].n_faces and signals[i].sharpness]
    frame_pool = [signals[i].sharpness for i in range(total)
                  if not signals[i].n_faces and signals[i].sharpness]
    face_med = float(np.median(face_pool)) if face_pool else None
    frame_med = float(np.median(frame_pool)) if frame_pool else None

    soft = 0
    prof = opts.profile
    # In a motion genre (sports, street, concert, documentary, night) softness is often
    # the CRAFT — a panning blur, a long exposure, a dancer at 1/15s. Halving the
    # relative bar means only a frame far softer than its pool can still fail, so an
    # intentional blur is left to rank rather than be binned outright.
    blur_rel = opts.blur_rel * (0.5 if prof.allow_motion else 1.0)
    if opts.detect_blur:
        for i in range(total):
            sig = signals[i]
            if not sig.sharpness:
                continue
            med = face_med if sig.n_faces else frame_med
            if not med:
                continue
            # THREE necessary conditions, so blur only rejects on strong, converging
            # evidence: far softer than its peers, soft in absolute terms, AND soft
            # relative to its OWN contrast. The third term is what spares an in-focus
            # low-texture frame (mist / ponchos / backlit skin) whose raw sharpness is
            # low only because the scene has little texture — its sharp_norm stays high.
            if (sig.sharpness < med * blur_rel
                    and sig.sharpness < opts.blur_abs
                    and sig.sharp_norm < opts.blur_norm):
                sig.focus_flag = True
                soft += 1
    else:
        for i in range(total):
            signals[i].focus_flag = False       # blur detection off — never reject on it
    if soft:
        log.info("Job %s: %d/%d frames flagged as genuinely out of focus (%s)",
                 job.id, soft, total, opts.blur)

    # 1c) AESTHETIC SCORE — ranked against THIS shoot, not an absolute curve.
    # The old score used 1-exp(-sharp/60), which saturates to 1.0 for every real
    # photo (previews score in the thousands), so sharpness — 70% of the weight —
    # carried no information and frames were effectively ranked by rule-of-thirds
    # alone. Percentile ranking restores the discrimination: the sharpest frame in
    # the shoot gets 1.0, the softest 0.0, everything in between spreads out.
    def _pct(vals):
        arr = np.asarray(vals, dtype=np.float64)
        order = arr.argsort().argsort().astype(np.float64)
        return order / max(1, len(arr) - 1)

    # INTENT — what kind of picture this is. Frames are ranked ONLY against frames of
    # the same intent (a ring macro is not competing with a bride close-up).
    if progress_cb:
        progress_cb("cull", int(total * 0.86), total, "Reading photographic intent")
    intents = intent_mod.classify([f.preview_path for f in job.frames], signals)
    for i in range(total):
        signals[i].intent = intents.get(i, intent_mod.DECOR)

    # Percentile-rank sharpness WITHIN each intent pool, not across the whole shoot.
    #
    # This was the bug that binned detail work. `sharpness` is the FACE CROP when a face
    # was found and the WHOLE FRAME otherwise — different scales entirely. Pooling them
    # together (measured on 160 real frames from this photographer's catalogs) gave
    # face-crop a median of 2206 against whole-frame's 1170, so no-face frames landed at
    # a mean percentile rank of 0.22 while portraits sat at 0.52: a systematic 31-point
    # penalty on decor/detail purely from WHICH POOL they fell in, with sharp_r carrying
    # 46% of their score. Rings, flowers and invitations were ranked to the bottom of
    # every shoot by a units mismatch, not by being worse photographs.
    #
    # Note the blur gate in 1b already pools face/frame separately for exactly this
    # reason — this brings the ranking in line with it, and goes further by splitting on
    # intent rather than merely on "has a face".
    sharp_r = np.zeros(total, dtype=np.float64)
    tone_r = np.zeros(total, dtype=np.float64)
    for _kind, idxs in intent_mod.pools(intents).items():
        # A pool of one has no spread to rank against; give it the neutral middle rather
        # than argsort's 0.0, which would read as "worst frame in the shoot".
        if len(idxs) < MIN_POOL:
            for i in idxs:
                sharp_r[i] = tone_r[i] = 0.5
            continue
        sp = _pct([signals[i].sharpness for i in idxs])
        tn = _pct([signals[i].tone for i in idxs])
        for j, i in enumerate(idxs):
            sharp_r[i] = sp[j]
            tone_r[i] = tn[j]
    for i in range(total):
        sig = signals[i]
        has_face = bool(sig.n_faces)
        if _MODULAR_CULL:
            # Stage 1+3: rank the frame with ITS scene's head. sharp_r/tone_r (shoot-relative
            # percentiles) feed the head via the signal fields it reads; the head decides how
            # much each matters for THIS kind of shot (a reception frame ignores sharpness).
            scene = classify_scene(sig)
            sig.aesthetic = float(score_in_category(sig, scene))
        elif has_face:
            # Legacy global formula. Faces present: eyes and expression are what a
            # photographer actually judges.
            sig.aesthetic = float(
                0.34 * sharp_r[i]
                + 0.24 * sig.eye_score          # open eyes beat everything else
                + 0.14 * sig.expression         # smile / engaged expression
                + 0.12 * sig.composition
                + 0.10 * tone_r[i]
                + 0.06 * sig.face_prominence    # subject actually fills the frame
            )
        else:
            # No faces (details, decor, venue): sharpness/tone/composition carry it.
            sig.aesthetic = float(
                0.46 * sharp_r[i]
                + 0.28 * sig.composition
                + 0.26 * tone_r[i]
            )
        if not sig.exposure_ok:
            sig.aesthetic *= 0.35
        if sig.blink_flag:
            sig.aesthetic *= 0.30
        # PERSONAL TASTE — blend the photographer's learned preference into the ranking, so the
        # best-of-burst pick leans toward the kind of frame THEY select. Nudge only (weighted,
        # clamped); the hard-defect gate is untouched, so a keeper can never be lost by it.
        if _PERSONAL_PREF is not None:
            try:
                sig.aesthetic = float((1.0 - _PREF_W) * sig.aesthetic
                                      + _PREF_W * _PERSONAL_PREF.score(sig))
            except Exception:  # noqa: BLE001
                pass
        # VISION FUSION (spec §12) — blend the enabled vision-module signals (blur/composition/
        # pose/subject/face-quality/eye/event) into the ranking score. No-op if none are present.
        _vision_fuse(sig)
        # Ranking uses the aesthetic score; the quality GATE still uses quality_score.
        sig.quality_score = round(float(np.clip(sig.aesthetic, 0.0, 1.0)), 4)

    # 2) burst grouping in capture-time order
    order = sorted(
        range(len(job.frames)),
        key=lambda i: (job.frames[i].capture_epoch
                       if job.frames[i].capture_epoch is not None else float("inf"),
                       job.frames[i].basename),
    )
    epochs = {i: job.frames[i].capture_epoch for i in range(len(job.frames))}
    if progress_cb:
        progress_cb("cull", int(total * 0.92), total, "Grouping duplicates & bursts")
    clusters = {i: job.frames[i].cluster_id for i in range(len(job.frames))}
    if opts.detect_duplicates:
        gcfg = GroupConfig(phash_max_hamming=opts.dupe_phash,
                           embed_min_cosine=opts.dupe_cosine,
                           time_max_gap_s=opts.dupe_gap_s,
                           scene_aware=_MODULAR_CULL)   # Stage 2: portraits group with portraits
        groups = group_frames(order, signals, epochs, clusters, gcfg)
    else:
        # Duplicate detection off: every frame is its own group, so nothing is ever
        # demoted to Extra for being "similar" — each photo is judged on its own.
        groups = {i: i for i in range(len(job.frames))}

    # Stage 4: protect a genuinely creative frame from the blur reject. A silhouette,
    # backlit, low/high-key or intentional-motion frame is craft, not a focus miss — so its
    # focus_flag must not bin it. Only clears the BLUR gate; blink/exposure gates still apply.
    if _MODULAR_CULL:
        for i in range(total):
            if signals[i].focus_flag and getattr(signals[i], "creative_score", 0.0) >= _CREATIVE_PROTECT_MIN:
                signals[i].focus_flag = False

    # 3) three-bucket classification (cap constrains Selected only)
    if progress_cb:
        progress_cb("cull", int(total * 0.97), total, "Choosing keepers")
    # Frame identity for the classifier's deterministic tie-break (capture time, then name).
    meta = {i: (job.frames[i].capture_epoch, job.frames[i].basename)
            for i in range(len(job.frames))}
    results = classify(list(range(len(job.frames))), signals, groups, delivery_cap=cap,
                       per_group=opts.keepers_per_group,
                       extras_per_group=opts.extras_per_group,
                       strict=opts.strict, meta=meta,
                       headline_faces_only=bool(opts.profile.expect_faces))

    # The photographer's colour labels are HARD instructions — read once, applied strictly.
    color_labels = _read_color_labels(job.catalog_path)
    n_forced_sel = n_forced_rej = 0

    counts = {"Selected": 0, "Extra": 0, "Rejected": 0}
    for i, f in enumerate(job.frames):
        r = results[i]
        f.quality_score = r.quality_score
        f.blink_flag = r.blink_flag
        f.focus_flag = r.focus_flag
        f.duplicate_group = r.duplicate_group
        f.bucket = r.bucket
        f.reason = r.reason
        # STRICT colour-label override — your explicit decision wins over the model.
        lbl = color_labels.get(f.basename)
        if lbl in _LABEL_REJECT and f.bucket != "Rejected":
            f.bucket, f.reason = "Rejected", f"{lbl} label — you marked this not-selected"
            n_forced_rej += 1
        elif lbl in _LABEL_SELECT and f.bucket != "Selected":
            f.bucket, f.reason = "Selected", f"{lbl} label — you marked this a keeper"
            n_forced_sel += 1
        counts[f.bucket] += 1
    if n_forced_sel or n_forced_rej:
        log.info("Job %s: colour labels forced %d Selected, %d Rejected",
                 job.id, n_forced_sel, n_forced_rej)

    job.state = JobState.CULLED.value
    job.clusters = {**job.clusters, "cull_counts": counts}
    job.save()
    log.info("Job %s culled: %s", job.id, counts)

    # Push the verdicts into the catalog they came from, so the photographer opens
    # Lightroom to a finished cull instead of redoing it by hand. Flag + stars +
    # colour label (see CULL_MARKS). A rolling backup is taken first.
    #
    # This must NEVER fail the cull: the cull itself is done and saved above, and a
    # locked catalog (Lightroom open) is an ordinary, recoverable situation — it is
    # reported on the job and the photographer can write again later.
    if getattr(job, "catalog_path", None) and _WRITE_CULL_TO_CATALOG:
        try:
            report = write_cull_to_catalog(job.catalog_path, job.frames,
                                           progress_cb=progress_cb,
                                           color_labels=job.color_labels)
        except Exception as e:                       # noqa: BLE001 — see above
            report = {"ok": False, "error": str(e)}
        if not report.get("ok"):
            log.warning("cull not written to catalog: %s", report.get("error"))
        else:
            log.info("Cull written to catalog: %s", report.get("counts"))
        job.clusters = {**job.clusters, "cull_write": report}
        job.save()
    elif _WRITE_CULL_TO_CATALOG:
        # FOLDER cull — there is no catalog, so the verdict is written as an XMP sidecar next to
        # each RAW (star rating + colour label). Lightroom reads these on import, so the cull
        # shows up when the photographer adds the folder. Never fails the cull.
        try:
            from ..delivery.catalog_write import write_cull_sidecars
            report = write_cull_sidecars(job.frames, color_labels=job.color_labels,
                                         progress_cb=progress_cb)
            log.info("Cull written as %d XMP sidecars (%d errors)",
                     report.get("written", 0), report.get("errors", 0))
        except Exception as e:                       # noqa: BLE001 — see above
            report = {"ok": False, "error": str(e), "mode": "sidecar"}
            log.warning("cull sidecars not written: %s", e)
        job.clusters = {**job.clusters, "cull_write": report}
        job.save()

    return job

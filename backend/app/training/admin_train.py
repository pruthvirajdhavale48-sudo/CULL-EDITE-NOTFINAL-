"""Admin-only style training that WORKS on real Lightroom catalogs.

The original `build_samples_from_catalog` linked Smart Previews by basename
prefix, which never matches real Lightroom previews (they're UUID-named). This
builder uses the correct catalog mapping (`AgDNGProxyInfo.fileUUID ==
AgLibraryFile.id_global`) and decodes the lossy Smart Preview DNGs with macOS
`sips` (libraw can't). The trained model (`style_ridge.npz`) is what the app's
StylePredictor consumes for AI WB/Exposure, so a fresh train auto-improves them.

A version manifest (`style_model.json`) records what's installed, so the app can
tell when a newer published model is available.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from ..ingest.smart_preview_source import list_folder_previews, smart_previews_dir, decode_to_jpeg
from . import lrcat
from .dataset import Sample
from .develop_params import TARGET_NAMES
from .features import extract_features
from .train import STYLE_DIR, NUMPY_MODEL, STATS_JSON, train

log = logging.getLogger("cullandedit.admin_train")

MODEL_MANIFEST = STYLE_DIR / "style_model.json"

# `sips` is a subprocess, so the decode parallelises nearly linearly. Matches the
# ingest path's worker count; 8 is the measured plateau for this work on this machine.
_DECODE_WORKERS = int(os.environ.get("CULLEDIT_TRAIN_WORKERS",
                                    min(8, max(2, (os.cpu_count() or 4)))))


# --- trainable ASPECTS -------------------------------------------------------------
# What the photographer can choose to train, mapped onto the model's own target groups.
# A catalog is rarely uniformly good: the WB may be exactly right while the tone was
# rushed, or a set may be graded to a client's taste you don't want the model to absorb.
# Training per aspect lets a catalog teach the parts it is actually good at.
#
# Crop & Straightening is trained DIFFERENTLY from the sliders, and deliberately so.
# MEASURED (see crop_style.py): a ridge on the 48 image features cannot predict crop
# geometry — every crop target scored at or WORSE than predicting the mean, because those
# features are colour statistics and crop/rotation are geometry. So it is not a regression
# head; it learns the photographer's crop/straighten PREFERENCES (how far they rotate, how
# tight they crop, how often) and feeds them to the existing geometric engines in
# app/straighten/ and app/crop/. Those engines find the horizon and score compositions
# already; what they cannot know is this photographer's tolerance.
ASPECTS: Dict[str, Dict[str, object]] = {
    "wb": {
        "label": "Temperature & Tint",
        "groups": ("wb",),
        "hint": "Learns the white balance you choose per scene.",
    },
    "exposure": {
        "label": "Exposure",
        "groups": (),
        "targets": ("exposure",),          # exposure lives inside the 'tone' group
        "hint": "Learns how bright you take a photo.",
    },
    # Two controls, not one: a photographer may trust their straightening and not their
    # cropping (or the reverse), and training one must leave the other exactly as it was.
    "straighten": {
        "label": "Straightening",
        "groups": (),
        "targets": (),            # NOT slider targets — see the note above
        "style": "straighten",    # handled by crop_style.learn_from_catalogs
        "hint": "Learns how far you rotate a photo, and how small a tilt you bother to fix.",
    },
    "crop": {
        "label": "Cropping",
        "groups": (),
        "targets": (),
        "style": "crop",
        "hint": "Learns how tight you crop, and how often.",
    },
    "profile": {
        "label": "AI Profile",
        "groups": ("tone", "presence", "curve", "calibration", "hsl", "split"),
        "exclude": ("exposure",),          # ...so it is not double-owned
        "hint": "Contrast, highlights, shadows, whites, blacks, colour, split toning "
                "and tone curve.",
    },
}


def aspect_targets(aspects) -> List[str]:
    """Target names covered by `aspects`. None/empty => every target (train everything)."""
    from .develop_params import PARAMS
    if not aspects:
        return list(TARGET_NAMES)
    out: List[str] = []
    for key in aspects:
        spec = ASPECTS.get(key)
        if not spec:
            continue
        names = set(spec.get("targets") or ())
        groups = set(spec.get("groups") or ())
        if groups:
            names |= {p.name for p in PARAMS if p.group in groups}
        names -= set(spec.get("exclude") or ())
        out.extend(n for n in TARGET_NAMES if n in names)
    return list(dict.fromkeys(out))       # de-duped, in TARGET_NAMES order


def aspect_choices() -> List[dict]:
    """[{key,label,hint,n_targets}] for the admin UI."""
    return [{"key": k, "label": v["label"], "hint": v["hint"],
             "n_targets": len(aspect_targets([k]))} for k, v in ASPECTS.items()]


def _merge_models(old_model, prev_n: int, new_model, n_new: int, cols=None):
    """Photo-count-weighted average of two linear models in RAW feature space, so
    a new catalog can be added to the existing model WITHOUT re-reading the old
    catalogs. Approximate but effective for a consistent editing style.

    `cols` restricts the merge to those TARGET columns — the rest keep the OLD model's
    weights exactly. That is what makes per-aspect training real: training WB from a
    catalog must not quietly drag its tone or colour along with it.
    """
    import numpy as np
    from .regressor_numpy import HeteroscedasticRidge

    def to_raw(m):
        mu, sd = np.asarray(m.mu, float), np.asarray(m.sd, float)
        d = len(mu)
        def conv(W):  # standardized weights -> raw-feature coef + bias
            coef = W[:d] / sd[:, None]
            bias = W[d] - (W[:d] * (mu / sd)[:, None]).sum(0)
            return coef, bias
        return conv(m.W), conv(m.Wv)

    w_old, w_new = prev_n / (prev_n + n_new), n_new / (prev_n + n_new)
    (c1, b1), (cv1, bv1) = to_raw(old_model)
    (c2, b2), (cv2, bv2) = to_raw(new_model)
    d = c1.shape[0]
    m = HeteroscedasticRidge(l2=new_model.l2)
    m.mu, m.sd = np.zeros(d), np.ones(d)

    def blend(a_c, a_b, b_c, b_b):
        """Weighted blend, but ONLY on `cols` — every other target keeps the old model
        untouched. Without this, 'train Temperature & Tint' would still pull the
        catalog's tone and colour into the model behind the photographer's back."""
        c = a_c * w_old + b_c * w_new
        bb = a_b * w_old + b_b * w_new
        if cols is not None:
            keep = np.ones(a_c.shape[1], bool)
            keep[list(cols)] = False        # untouched targets -> old weights verbatim
            c[:, keep] = a_c[:, keep]
            bb[keep] = a_b[keep]
        return np.vstack([c, bb])

    m.W = blend(c1, b1, c2, b2)
    m.Wv = blend(cv1, bv1, cv2, bv2)
    return m

# When a catalog doesn't store the camera's as-shot WB (common — Lightroom keeps
# only the final absolute value), anchor the WB target to a fixed neutral so the
# model learns the ABSOLUTE white balance you set (delta from 5500K/0). The
# resolver falls back to the same 5500K when a frame has no as-shot, so
# resolved_temp = 5500 + predicted_delta reconstructs your absolute WB.
NEUTRAL_TEMP = 5500.0
NEUTRAL_TINT = 0.0


def _sp_index(lrcat_path: str) -> dict:
    """basename -> Smart Preview DNG path, across every folder in the catalog."""
    from pathlib import Path as _P
    cat = _P(lrcat_path)
    if smart_previews_dir(cat) is None:
        return {}
    # list_folder_previews needs a folder; enumerate distinct catalog folders.
    import sqlite3
    con = sqlite3.connect(f"file:{cat.as_posix()}?immutable=1&mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    folders = [r[0] for r in con.execute(
        """SELECT DISTINCT COALESCE(rf.absolutePath,'')||COALESCE(fol.pathFromRoot,'')
           FROM AgLibraryFolder fol LEFT JOIN AgLibraryRootFolder rf ON rf.id_local=fol.rootFolder""")]
    con.close()
    idx: dict = {}
    for folder in folders:
        for it in list_folder_previews(cat, folder.rstrip("/")):
            idx[it["base"]] = it["sp_path"]
    return idx


def _gather_jobs(catalog_paths: List[str]):
    """List every (record, smart-preview path) to decode across all catalogs —
    lets us report an accurate total up front for the progress bar."""
    jobs = []
    for cat in catalog_paths:
        records = lrcat.read_catalog(cat)
        sp_by_base = _sp_index(cat)
        for rec in records:
            if rec.temperature is None or rec.exposure is None:
                continue
            sp = sp_by_base.get(rec.basename)
            if sp:
                jobs.append((rec, sp))
    return jobs


def build_samples(lrcat_path: str) -> List[Sample]:
    return _decode_samples(_gather_jobs([lrcat_path]))


def _build_registries(jobs):
    """CameraRegistry + LensRegistry from THESE catalogs. Learned, never hardcoded — the
    bodies that matter are the ones the photographer actually shoots."""
    from .camera import CameraRegistry, LensRegistry
    cams = [getattr(rec, "camera", None) for rec, _ in jobs]
    lenses = [getattr(rec, "lens", None) for rec, _ in jobs]
    return CameraRegistry.from_models(cams), LensRegistry.from_models(lenses)


def _meta_of(rec):
    from .camera import CameraMetadata
    return CameraMetadata(
        model=getattr(rec, "camera", None), lens=getattr(rec, "lens", None),
        iso=getattr(rec, "iso", None), aperture=getattr(rec, "aperture", None),
        focal=getattr(rec, "focal", None), shutter=getattr(rec, "shutter", None),
    )


# Set CULLEDIT_FEATURE_CACHE=0 to force a full re-decode (e.g. after changing what
# `extract_features` computes without bumping EXTRACTOR_VERSION).
def _open_feature_cache():
    """The decode cache, or None when disabled/unavailable. Never fatal: a training run
    that cannot cache is merely slow, and slow beats refusing to train."""
    import os as _os
    if _os.environ.get("CULLEDIT_FEATURE_CACHE", "1") != "1":
        return None
    try:
        from .feature_cache import FeatureCache
        return FeatureCache("train")
    except Exception as e:                           # noqa: BLE001
        log.warning("feature cache unavailable (%s); decoding every photo", e)
        return None


def _as_shot_anchor(sp_path):
    """(temp, tint) the camera was set to, from the Smart Preview's own AsShotNeutral.

    Isolated and defensive on purpose: a preview we can't read must cost the sample its
    anchor, never the whole training run. Cheap enough to run per photo (~2 ms, a
    tifffile tag read rather than an exiftool subprocess).
    """
    try:
        from ..ingest.preview_decode import as_shot_temp_tint
        return as_shot_temp_tint(str(sp_path))
    except Exception as e:                           # noqa: BLE001 — never fail a run
        log.debug("as-shot anchor unavailable for %s (%s)", sp_path, e)
        return None


def _decode_samples(jobs, progress_cb=None, schema=None) -> List[Sample]:
    """Decode each Smart Preview -> features -> Sample, reporting progress.

    `schema` decides the feature vector. None = v1 (the 48 image features), so every
    existing caller keeps its exact behaviour.
    """
    samples: List[Sample] = []
    total = len(jobs)
    # The decode is ~340 ms/photo and the fit is seconds, so the decode IS the cost of
    # training: 62,000 photos serially is ~6 hours. `sips` is a SUBPROCESS, so it
    # parallelises almost linearly — the ingest path has always used a thread pool for
    # exactly this work, while training did it one photo at a time.
    #
    # Cache the 48-dim image vector (the only part that needs pixels); the schema-dependent
    # camera/lens columns are rebuilt below on every run, so changing a registry or the
    # schema costs nothing and can never read a stale one-hot.
    cache = _open_feature_cache()
    hits = 0
    lock = threading.Lock()
    # DINOv2 embedding (SCHEMA_V3, upgrade rollout step a) — computed here only when the schema asks
    # for it, from the SAME decoded preview (it's gone after the temp dir closes). Gated: with a v1/v2
    # schema this is never touched and the decode is byte-identical to before.
    _want_dino = bool(schema is not None and getattr(schema, "use_dinov2", False))
    from .features import dinov2_embed as _dino

    def _pixels(idx_job):
        """Decode + extract for ONE photo. Returns (index, base_feats, cached_meta).

        Only this half is threaded: it is subprocess- and I/O-bound. Everything that
        touches shared state (the cache, the sample list) happens on the main thread, so
        there is no lock contention in the hot path and results stay deterministic.
        """
        i, (rec, sp) = idx_job
        if _CANCEL.is_set():
            raise _Cancelled()
        got = cache.get(str(sp)) if cache else None
        if got is not None and not _want_dino:      # cache has no DINOv2 — decode fresh when needed
            return i, got[0], got[1], None
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / f"{rec.basename}.jpg"
            if decode_to_jpeg(sp, out, max_px=512):
                base = got[0] if got is not None else extract_features(str(out))
                cmeta = got[1] if got is not None else None
                dv = _dino(str(out)) if _want_dino else None
                return i, base, cmeta, dv
        return i, None, None, None

    decoded: Dict[int, tuple] = {}
    with ThreadPoolExecutor(max_workers=_DECODE_WORKERS) as ex:
        done = 0
        for i, base_feats, cmeta, dvec in ex.map(_pixels, enumerate(jobs)):
            decoded[i] = (base_feats, cmeta, dvec)
            done += 1
            if progress_cb and (done % 50 == 0 or done == total):
                progress_cb("reading", done, total, f"Reading photos… {done}/{total}")

    for i, (rec, sp) in enumerate(jobs):
        base_feats, cmeta, dvec = decoded.get(i, (None, None, None))
        if cmeta is not None:
            hits += 1
        if base_feats is None:
            continue
        # Extend the SAME 48-dim vector rather than re-decoding the preview (dvec = DINOv2 or None).
        feats = schema.extend(base_feats, _meta_of(rec), dinov2=dvec) if schema is not None else base_feats
        if feats is None:
            continue

        # THE ANCHOR MUST MATCH THE ONE INFERENCE USES, or every prediction is biased by
        # the difference.
        #
        # The catalog rows carry no as-shot WB (measured: 0 of 400 rows on kishor 3), so
        # this used to fall back to a flat 5,500 K and the learned target became
        # `photographer_temp - 5500`. But the resolver applies that as a DELTA on top of
        # the real per-photo anchor (`resolver._wb_anchor` -> `wb.temp_from_raw`), so
        # production computed `real_anchor + photographer_temp - 5500`.
        #
        # MEASURED on kishor 3: the real anchor is median 4762 K, so even a PERFECT model
        # was -738 K on every frame — the whole shoot too COOL. (An earlier pass reported
        # +1402 K; that anchor was computed without the camera's ColorMatrix2 and was
        # wrong. The matrix is mandatory — see preview_decode.as_shot_temp_tint.)
        #
        # The anchor was always recoverable: the Smart Preview's own AsShotNeutral,
        # through the SAME kelvin conversion the resolver uses (250/250 frames). The
        # 5,500 K fallback survives only for a preview with no neutral.
        as_shot_temp = rec.as_shot_temp
        as_shot_tint = rec.as_shot_tint
        if as_shot_temp is None:
            anchor = tuple(cmeta["anchor"]) if (cmeta and cmeta.get("anchor")) \
                else _as_shot_anchor(sp)
            if anchor is not None:
                as_shot_temp = anchor[0]
        if as_shot_temp is None:
            as_shot_temp = NEUTRAL_TEMP

        # TINT IS *NOT* ANCHORED TO THE RAW NEUTRAL — measured, and the opposite of
        # temperature.
        #
        # The same `kelvin.neutral_to_temp_tint` call that gives an excellent temperature
        # gives a tint that is mostly noise. MEASURED over all three catalogs (n=1200):
        # the derived tint anchor has median +11.3 but **stdev 30.2**, running to the
        # -150 clamp, while the photographer's actual tint has stdev just **7.1**. So
        # anchoring tint injects four times more noise than the signal it is anchoring:
        # predicting the anchored target costs MAE 12.72 against 5.38 for predicting tint
        # absolutely, and the first full retrain came out 62% WORSE on tint than simply
        # predicting the mean (`beats_baseline: False`).
        #
        # So tint keeps the absolute convention (anchor 0). This matches the resolver,
        # whose `_tint_anchor` falls back to 0 whenever the RAW carries no trustworthy
        # neutral, and it is the configuration the benchmark prefers.
        if as_shot_tint is None:
            as_shot_tint = NEUTRAL_TINT

        values = dict(rec.develop or {})
        values["temp_delta"] = float(rec.temperature - as_shot_temp)
        values["tint_delta"] = float((rec.tint or 0.0) - as_shot_tint)
        values["exposure"] = float(rec.exposure)
        meta = _meta_of(rec)
        samples.append(Sample(
            basename=rec.basename, cluster_key=rec.folder_key, features=feats,
            as_shot_temp=float(as_shot_temp), as_shot_tint=float(as_shot_tint),
            values=values, crop=rec.crop,
            camera=getattr(meta, "model", None), lens=getattr(meta, "lens", None),
        ))
        if cache is not None and cmeta is None:
            cache.put(str(sp), base_feats,
                      {"anchor": [float(as_shot_temp), float(as_shot_tint)]})

    if cache is not None:
        cache.flush()
        log.info("feature cache: %d/%d hits, %d entries stored", hits, total, len(cache))
    return samples


def train_from_catalogs(catalog_paths: List[str], progress_cb=None,
                       aspects: Optional[List[str]] = None,
                       rebuild: bool = False) -> dict:
    """Add catalog(s) to the model. Decodes ONLY the new catalogs, trains on them,
    then MERGES into the existing model (weighted by photo count) — so previously
    trained catalogs are kept and never re-read. progress_cb(phase,done,total,msg).

    `aspects` (see ASPECTS) restricts WHAT is learned: ["wb"] takes only Temperature &
    Tint from this catalog and leaves tone/colour exactly as they were. None = all.

    `rebuild=True` DISCARDS the existing model and trains only on `catalog_paths`.

    Why this exists: merging is approximate (a photo-count-weighted average of two linear
    models in raw feature space), and re-adding an already-included catalog is otherwise a
    NO-OP — the code keeps the old model rather than double-count it, because it cannot
    subtract the old copy. That combination means a model that has drifted CANNOT be
    corrected by re-training: every path preserves it. Measured on the shipped 62,225-photo
    model, `param_darks` had bias 0.00 where all three training catalogs contain a constant
    35, and `vibrance` had bias 6.36 where they contain 0 — the photographer's own look,
    predicted wrong, with no way to fix it. Rebuild is the way out: pass every catalog in
    ONE run and the model is fit from scratch on exactly that data.
    """
    from .regressor_numpy import HeteroscedasticRidge

    prev = local_model_info()
    prev_installed = bool(prev.get("installed") and NUMPY_MODEL.exists()) and not rebuild
    prev_n = int(prev.get("n_samples", 0)) if prev_installed else 0
    prev_catalogs = list(prev.get("catalogs", [])) if prev_installed else []
    old_model = HeteroscedasticRidge.load(NUMPY_MODEL) if (prev_installed and prev_n > 0) else None

    if progress_cb:
        progress_cb("scanning", 0, 0, "Scanning catalogs…")

    # --- Crop & Straightening -------------------------------------------------------
    # Deliberately BEFORE the Smart-Preview gate below: crop and angle are read from the
    # catalog's develop TEXT, not from pixels, so this still works on a catalog whose
    # previews can't be decoded. It also never blocks the run — a catalog with no crop
    # data simply leaves the engines on their defaults.
    crop_style_result = None
    _style_parts = {k for k in ("straighten", "crop")
                    if aspects is None or k in aspects}
    if _style_parts:
        try:
            from . import crop_style as _cs
            st = _cs.learn_from_catalogs(catalog_paths, parts=_style_parts)
            if st.usable:
                _cs.save(st)
                crop_style_result = st.to_dict()
                log.info("crop style learned from %d photos: straighten %.0f%% "
                         "(%.2f-%.2f deg), crop %.0f%% (tightest %.2f)",
                         st.n_with_crop, st.straighten_rate * 100,
                         st.min_rotation or 0.0, st.max_rotation or 0.0,
                         st.crop_rate * 100, st.zoom_min or 1.0)
            else:
                log.info("crop style: %d photos with crop data — too few, keeping defaults",
                         st.n_with_crop)
                crop_style_result = {"skipped": True, "n_with_crop": st.n_with_crop}
        except Exception as e:                       # noqa: BLE001 — never fail a run
            log.warning("crop style learning failed (%s)", e)

    # "crop" ALONE needs no pixels, so return once it is learned rather than failing on
    # the Smart-Preview requirement the slider training has.
    if aspects and set(aspects) <= {"crop", "straighten"}:
        if crop_style_result and not crop_style_result.get("skipped"):
            return {"ok": True, "crop_style": crop_style_result,
                    "n_samples": crop_style_result.get("n_with_crop", 0)}
        return {"ok": False, "error": "No crop or straightening data in these catalogs. "
                "Lightroom only stores it for photos you actually cropped or rotated."}

    jobs = _gather_jobs(catalog_paths)
    if len(jobs) < 4:
        return {"ok": False, "error": f"Only {len(jobs)} usable photos "
                "(need >=4). Ensure the catalog has edited photos + Smart Previews."}
    # Feature schema v2: camera-aware. The registries are learned from THESE catalogs and
    # travel inside the .npz with the weights — see regressor_numpy.save().
    from .features import FeatureSchema, SCHEMA_V2
    cam_reg, lens_reg = _build_registries(jobs)
    # Cameras in, lens OUT — measured, not assumed. The lens one-hot costs +16 K of
    # held-out temperature error (419 -> 435 K, worse in 94% of 400 bootstrap resamples)
    # for ~120 extra dimensions, and no minimum-support threshold rescued it. Camera
    # identity does earn its place. See tools/experiment_lens_support.py.
    schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                           camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                           n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)
    log.info("feature schema v%d: %d features (%d cameras, lens columns off)",
             schema.version, schema.dim, len(cam_reg.slots))
    new_samples = _decode_samples(jobs, progress_cb, schema=schema)
    if len(new_samples) < 4:
        return {"ok": False, "error": f"Only {len(new_samples)} decodable photos (need >=4)."}

    if progress_cb:
        n = len(new_samples)
        progress_cb("training", n, n, f"Training on {n} new photos & merging…")
    stats = train(new_samples, schema=schema.to_dict())   # trains + SAVES (schema inside the npz)

    # Which TARGET columns this run is allowed to touch. None => every target.
    names = aspect_targets(aspects)
    cols = None if len(names) == len(TARGET_NAMES) else [TARGET_NAMES.index(n) for n in names]

    new_catalog_names = {Path(c).name for c in catalog_paths}
    # A v1 model and a v2 model have different feature spaces — their weights are not
    # comparable, let alone averageable. Blending them would produce a model whose columns
    # mean different things in different rows, which no metric would catch.
    # A model trained before a parameter was added has FEWER target columns, and column i
    # means a different slider in each — blending them would silently scramble the look.
    # (Adding SplitToning took the set 48 -> 53.) Refuse explicitly rather than rely on a
    # broadcast error, which would be an obscure crash instead of an explanation.
    if old_model is not None and old_model.W.shape[1] != len(TARGET_NAMES):
        log.warning("existing model has %d target columns, the parameter set now has %d — "
                    "cannot merge across parameter sets; the freshly trained model replaces "
                    "it (re-add every catalog in ONE run to keep them all)",
                    old_model.W.shape[1], len(TARGET_NAMES))
        old_model = None

    old_dim = int(old_model.W.shape[0] - 1) if old_model is not None else None
    if old_model is not None and old_dim != schema.dim:
        log.warning("existing model has %d features, new schema has %d — cannot merge "
                    "across schemas; the freshly trained model replaces it "
                    "(previous catalogs must be re-added to contribute)", old_dim, schema.dim)
        old_model = None

    if old_model is not None and not (new_catalog_names & set(prev_catalogs)):
        # Merge the new catalog into the existing model (keeps the old catalogs).
        new_model = HeteroscedasticRidge.load(NUMPY_MODEL)
        merged = _merge_models(old_model, prev_n, new_model, len(new_samples), cols=cols)
        merged.save(NUMPY_MODEL)
        total_n = prev_n + len(new_samples)
        catalogs = sorted(set(prev_catalogs) | new_catalog_names)
    else:
        # No prior model, or re-training a catalog already in the model → the
        # freshly trained model stands on its own (avoids double-counting).
        total_n = len(new_samples) if old_model is None else prev_n
        catalogs = sorted(set(prev_catalogs) | new_catalog_names) if old_model is not None else sorted(new_catalog_names)
        if old_model is not None:
            # keep the existing model; a re-train of an included catalog is a no-op
            # to the combined model (we can't subtract the old copy exactly).
            old_model.save(NUMPY_MODEL)

    if rebuild:
        # Fit from scratch on exactly these catalogs — no merge, no inherited drift.
        total_n = len(new_samples)
        catalogs = sorted(new_catalog_names)

    version = int(time.time())
    manifest = {
        "version": version,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples": total_n,
        "catalogs": catalogs,
        "aspects": sorted(aspects) if aspects else sorted(ASPECTS),
        "improvement_pct": stats.get("improvement_pct"),
        "targets": stats.get("targets"),
    }
    MODEL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MODEL_MANIFEST.write_text(json.dumps(manifest, indent=2))
    out = {"ok": True, "version": version, "n_samples": total_n, "stats": stats}
    if crop_style_result:
        out["crop_style"] = crop_style_result
    return out


# --- Background training + live progress (for the admin UI progress bar) -----
import threading  # noqa: E402

_TRAIN: dict = {
    "running": False, "phase": "idle", "done": 0, "total": 0,
    "message": "", "started_at": 0.0, "result": None, "error": None,
}
_CANCEL = threading.Event()


class _Cancelled(Exception):
    pass


def cancel_training() -> dict:
    if not _TRAIN["running"]:
        return {"ok": False, "error": "No training is running."}
    _CANCEL.set()
    _TRAIN.update(message="Cancelling…")
    return {"ok": True}


def train_state() -> dict:
    """Snapshot of the current/last training run, with a live ETA (seconds)."""
    st = dict(_TRAIN)
    done, total = st.get("done", 0), st.get("total", 0)
    elapsed = (time.time() - st["started_at"]) if st.get("started_at") else 0.0
    st["elapsed"] = round(elapsed, 1)
    st["pct"] = round(100.0 * done / total, 1) if total else (100.0 if st["phase"] == "done" else 0.0)
    # ETA from the decode rate (the dominant cost) while in the reading phase.
    if st["running"] and st["phase"] == "reading" and done > 0 and elapsed > 0:
        rate = done / elapsed
        remaining = max(0, total - done)
        st["eta"] = round(remaining / rate + 3.0, 0)  # +~3s for the train step
    elif st["running"] and st["phase"] in ("scanning", "training"):
        st["eta"] = None
    else:
        st["eta"] = 0
    return st


def start_training_async(catalog_paths: List[str],
                        aspects: Optional[List[str]] = None,
                        rebuild: bool = False) -> dict:
    if _TRAIN["running"]:
        return {"ok": False, "error": "Training is already running."}

    def _cb(phase, done, total, message):
        _TRAIN.update(phase=phase, done=done, total=total, message=message)

    def _run():
        _CANCEL.clear()
        _TRAIN.update(running=True, phase="scanning", done=0, total=0,
                      message="Starting…", started_at=time.time(), result=None, error=None)
        try:
            res = train_from_catalogs(catalog_paths, progress_cb=_cb, aspects=aspects,
                                      rebuild=rebuild)
            if res.get("ok"):
                _TRAIN.update(phase="done", message="Training complete.", result=res)
            else:
                _TRAIN.update(phase="error", error=res.get("error"), message=res.get("error"))
        except _Cancelled:
            _TRAIN.update(phase="cancelled", message="Training cancelled.")
        except Exception as e:  # noqa: BLE001
            log.exception("training failed")
            _TRAIN.update(phase="error", error=str(e), message=str(e))
        finally:
            _TRAIN["running"] = False
            _CANCEL.clear()

    threading.Thread(target=_run, daemon=True).start()
    return {"ok": True, "started": True}


def _trained_aspects() -> dict:
    """Which ASPECTS the installed model actually LEARNED, read from the weights.

    Not from the manifest: a manifest records what was ASKED for, the weights record what
    was achieved. A target whose column is all-zero was never taught (the catalogs never
    moved that slider), and the Edit screen should say so rather than show a toggle that
    looks identical whether the model knows anything or not.
    """
    out = {k: False for k in ASPECTS}
    try:
        import numpy as np
        from .regressor_numpy import HeteroscedasticRidge
        if not NUMPY_MODEL.exists():
            return out
        W = HeteroscedasticRidge.load(NUMPY_MODEL).W
        for key in ASPECTS:
            idx = [TARGET_NAMES.index(n) for n in aspect_targets([key])
                   if TARGET_NAMES.index(n) < W.shape[1]]
            # "Learned" means SOME column of this aspect carries an opinion — a weight or
            # a bias. A bias alone counts: the photographer's split toning is a CONSTANT,
            # and a constant is a real thing to have learned.
            out[key] = bool(idx) and any(float(np.abs(W[:, i]).sum()) > 1e-9 for i in idx)
    except Exception as e:
        log.debug("could not read trained aspects: %s", e)
    return out


def local_model_info() -> dict:
    base = {"path": str(NUMPY_MODEL), "installed": NUMPY_MODEL.exists(),
            "trained_aspects": _trained_aspects()}
    if MODEL_MANIFEST.exists():
        try:
            m = json.loads(MODEL_MANIFEST.read_text())
            m.update(base)
            return m
        except Exception:
            pass
    return {"version": 0, **base}


def install_model_bytes(data: bytes, version: int, manifest: dict | None = None) -> dict:
    """Write a downloaded model (+ manifest) into place for the StylePredictor."""
    STYLE_DIR.mkdir(parents=True, exist_ok=True)
    NUMPY_MODEL.write_bytes(data)
    m = manifest or {"version": version}
    m["version"] = version
    MODEL_MANIFEST.write_text(json.dumps(m, indent=2))
    return {"ok": True, "version": version}

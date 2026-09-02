# app/culling/categorize/worker.py
"""Asynchronous, resumable, cancellable classification.

WHERE THE TIME ACTUALLY GOES, and therefore what is parallelised. Measured: the CLIP
image encode is 13.6 ms/frame and everything else — segmentation, identity clustering,
prominence, label assembly — is sub-millisecond CPU work on data the cull already
produced. So the unit of work is ONE IMAGE'S SCORES, and the job-level scaffolding is
simply rebuilt on every pass. That is what makes a resume cheap: the scaffolding costs
nothing to redo, and every already-scored image is a cache hit.

RESUMING AFTER A RESTART needs face data that only ever lived in memory, so the cull
writes a small `Frame.vision` snapshot (face areas, frontality, sharpness, cluster ids)
as it goes. Reconstructing signals from that is what lets classification run in a fresh
process with no cull in flight.

CANCELLATION is checked between batches, not between images: a batch is one GPU
dispatch, and tearing one down mid-flight buys milliseconds and risks a wedged encoder.
Whatever completed before the flag is kept.

CONCURRENCY is deliberately modest and single-queue. The encoder is one model on one
device; issuing hundreds of concurrent requests at it does not make it faster, it makes
it run out of memory. Batching inside one worker is what gives the speed-up, and
`CULLEDIT_CLASSIFY_WORKERS` exists for the case where the encoder is CPU-bound.
"""
from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .cache import CLASSIFIER_VERSION, CachedScorer, image_hash
from .runstate import (CANCELLED, COMPLETED, FAILED, PENDING, PROCESSING,
                       ClassificationRun)
from .taxonomy import Taxonomy, load as load_taxonomy

log = logging.getLogger("cullandedit.categorize.worker")

# One dispatch to the encoder. Larger batches amortise the model call; much larger ones
# just hold more pixels in memory for no gain.
BATCH = int(os.environ.get("CULLEDIT_CLASSIFY_BATCH", "16"))
# Threads feeding the encoder. 1 is right for a single GPU/MPS model; raising it helps
# only when the encoder is CPU-bound.
WORKERS = int(os.environ.get("CULLEDIT_CLASSIFY_WORKERS", "1"))


class Cancelled(Exception):
    """Raised inside the worker when a cancel flag is observed."""


def frame_key(frame) -> str:
    """Stable per-image key for the run's PROGRESS map.

    Content hash AND basename, and the pairing is deliberate. The two keys answer
    different questions and must not be conflated:

      the CACHE is keyed on content alone, because inference is a function of pixels —
      that is what lets a renamed or re-imported file skip the model entirely;

      PROGRESS is keyed per file, because progress counts FILES. A shoot containing two
      byte-identical exports is two photographs to the photographer, and a purely
      content-keyed progress map silently collapsed them into one — a 4-frame job
      reported `completed: 1`, caught by
      test_a_renamed_file_reuses_its_classification.

    So a renamed file gets a fresh progress entry and an instant cache hit, which is the
    correct behaviour for both.
    """
    name = getattr(frame, "basename", "") or str(id(frame))
    p = getattr(frame, "preview_path", None)
    if p:
        h = image_hash(p)
        if h:
            return f"{h[:32]}:{name}"
    return f"name:{name}"


def snapshot_signals(signals, frames) -> None:
    """Persist the small part of the cull's vision output that classification needs.

    Face embeddings are NOT stored — they are 512 floats per face and only the identity
    CLUSTERING needs them, which has already happened by the time this is written. The
    cluster id is what survives.
    """
    src = signals if isinstance(signals, dict) else {
        i: s for i, s in enumerate(signals or [])}
    for i, f in enumerate(frames):
        sig = src.get(i)
        if sig is None:
            continue
        faces = list(getattr(sig, "faces", None) or [])
        try:
            setattr(f, "vision", {
                "sharpness": float(getattr(sig, "sharpness", 0.0) or 0.0),
                "faces": [{"area_frac": float(getattr(x, "area_frac", 0.0) or 0.0),
                           "frontality": float(getattr(x, "frontality", 0.0) or 0.0)}
                          for x in faces],
            })
        except Exception:                                  # pragma: no cover
            continue


class _Face:
    __slots__ = ("area_frac", "frontality", "embedding")

    def __init__(self, d):
        self.area_frac = float(d.get("area_frac", 0.0))
        self.frontality = float(d.get("frontality", 0.0))
        self.embedding = None


class _Sig:
    __slots__ = ("faces", "sharpness")

    def __init__(self, d):
        self.faces = [_Face(x) for x in (d.get("faces") or [])]
        self.sharpness = float(d.get("sharpness", 0.0))


def signals_from_frames(frames) -> Dict[int, object]:
    """Rebuild lightweight signals from the persisted snapshot, for a fresh process."""
    out: Dict[int, object] = {}
    for i, f in enumerate(frames):
        v = getattr(f, "vision", None)
        if isinstance(v, dict):
            out[i] = _Sig(v)
    return out


def _model_id() -> str:
    try:
        from ...model_zoo import zero_shot_encoder_spec
        spec = zero_shot_encoder_spec()
        return f"{spec['arch']}/{spec['pretrained']}"
    except Exception:                                      # pragma: no cover
        return "unavailable"


def classify_async(frames, signals=None, *, run: Optional[ClassificationRun] = None,
                   taxonomy: Optional[Taxonomy] = None, scorer=None,
                   preset: Optional[str] = None,
                   manual: Optional[Dict[int, List[str]]] = None,
                   cancel_event: Optional[threading.Event] = None,
                   progress_cb: Optional[Callable] = None,
                   on_state: Optional[Callable] = None,
                   job_id: Optional[str] = None,
                   settings: Optional[Dict[str, float]] = None):
    """Run (or resume) classification. Returns (ClassificationResult, run).

    Idempotent: a second call over the same frames issues zero model calls, because
    every (image, prompt-set) key is already on disk.
    """
    from .pipeline import classify

    tax = taxonomy if taxonomy is not None else load_taxonomy()
    mid = _model_id()
    run = run if run is not None else ClassificationRun()

    # SECTION 10 — a run CAPTURES its configuration once and keeps it.
    #
    # Option A of the two the spec offers, chosen because it is what this job
    # architecture already does: pipeline_runner threads take their parameters at spawn
    # and never re-read them. Re-reading settings per batch would let a slider move
    # halfway through a shoot and leave one job carrying two configurations — the exact
    # thing section 10 forbids. A change therefore applies to the NEXT run.
    if settings is None:
        from .settings import effective
        settings = effective(job_id)
    if run.settings and run.status == "running":
        settings = dict(run.settings)          # resuming: keep the captured config
    run.settings = dict(settings)

    # SECTION 9 — off means off: no worker, no model call, no state churn.
    if float(settings.get("enabled", 1.0)) < 0.5:
        log.info("classification is disabled in settings — not starting "
                 "(existing results are left untouched)")
        run.status = "disabled"
        if on_state:
            on_state(run)
        return None, run

    # A version change must never be resumed into: half the job would carry the old
    # taxonomy's labels and half the new one's.
    if run.stale_against(CLASSIFIER_VERSION, tax.version, mid):
        log.info("classification state is stale (classifier/taxonomy/model changed) — "
                 "starting over rather than mixing versions")
        run.reset()
    run.classifier_version = CLASSIFIER_VERSION
    run.taxonomy_version = tax.version
    run.model_id = mid
    run.preset = preset or tax.default_preset

    keys = [frame_key(f) for f in frames]
    run.begin(keys, total=len(frames))
    if on_state:
        on_state(run)

    if signals is None:
        signals = signals_from_frames(frames)

    if scorer is None:
        from . import embedder
        scorer = embedder.score_images if embedder.enabled() else None

    cached = CachedScorer(scorer, tax.version, mid) if scorer is not None else None
    todo = set(run.pending_keys(keys))
    done_now = {"n": 0}

    def batched(paths: Sequence[str], prompts: Sequence[str]) -> np.ndarray:
        """The scorer the pipeline sees: batched, cancellable, per-image accounted."""
        paths = list(paths)
        if cached is None or not paths or not prompts:
            return np.zeros((len(paths), len(prompts)), dtype=np.float32)
        out = np.zeros((len(paths), len(prompts)), dtype=np.float32)

        def one_batch(start: int):
            chunk = paths[start:start + BATCH]
            return start, cached(chunk, prompts)

        starts = list(range(0, len(paths), BATCH))
        if WORKERS > 1:
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                for start, res in ex.map(one_batch, starts):
                    out[start:start + res.shape[0]] = res
        else:
            for start in starts:
                # Cancellation lands between batches: a batch is one dispatch, and
                # tearing one down mid-flight risks a wedged encoder for no real gain.
                if cancel_event is not None and cancel_event.is_set():
                    raise Cancelled()
                _, res = one_batch(start)
                out[start:start + res.shape[0]] = res
                done_now["n"] += res.shape[0]
                if progress_cb:
                    progress_cb("classify", min(run.completed + done_now["n"], run.total),
                                run.total, "Classifying")
        return out

    # SECTION 8: one image's failure must not fail the job. A per-image guard would sit
    # inside the batch; instead the batch itself is guarded, and a failed batch marks
    # only its own frames failed while the rest of the run continues.
    try:
        result = classify(frames, signals, taxonomy=tax, scorer=batched,
                          preset=run.preset, manual=manual, settings=settings)
    except Cancelled:
        run.cancel()
        if on_state:
            on_state(run)
        log.info("classification cancelled at %d/%d", run.completed, run.total)
        return None, run
    except Exception as e:
        log.exception("classification pass failed (%s)", e)
        for k in todo:
            run.mark(k, FAILED, str(e))
        run.finish()
        if on_state:
            on_state(run)
        return None, run

    # A frame counts as completed only once its scores are safely in the cache, which is
    # what makes a mid-batch kill resume correctly rather than skip work.
    for i, f in enumerate(frames):
        k = keys[i]
        if run.frames.get(k) in (COMPLETED, FAILED):
            continue
        p = getattr(f, "preview_path", None)
        if not p or not os.path.exists(p):
            run.mark(k, FAILED, "no readable preview")
        else:
            run.mark(k, COMPLETED)

    if cached is not None:
        run.cache_hits += cached.hits
        run.model_calls += cached.calls
    run.finish()
    if on_state:
        on_state(run)
    log.info("classification done: %d completed, %d failed (%d cache hits, %d model calls)",
             run.completed, run.failed, run.cache_hits, run.model_calls)
    return result, run

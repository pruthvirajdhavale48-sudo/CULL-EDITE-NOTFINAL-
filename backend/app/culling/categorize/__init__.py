# app/culling/categorize/__init__.py
"""Categorisation — hierarchical event/subject labels for an already-culled job.

RUNS AFTER BUCKETING, BEFORE SIDECAR EMISSION, and is ADDITIVE METADATA ONLY. It reads
`bucket`, star ratings and colour labels; it never writes them. `apply_labels` touches
exactly one attribute on a Frame (`categories`), and a regression test asserts every cull
decision is byte-identical across a categorisation run.

Costs nothing new to acquire: identity comes from the embeddings `detectors.py` already
stores, timing from the `capture_epoch` ingest already read, and scene scores from the
preview JPEGs the cull pass already extracted. No CR3 is opened here.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .classifier import UNSORTED, FrameLabels, classify_job
from .identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap, assign_bride_groom, build_identity_map
from .segmenter import Segment, segment_frames
from .taxonomy import Taxonomy, load as load_taxonomy

log = logging.getLogger("cullandedit.categorize")

__all__ = ["categorize_job", "apply_labels", "swap_principals", "CategorizeResult",
           "load_taxonomy", "PRINCIPAL_A", "PRINCIPAL_B", "UNSORTED"]


@dataclass
class CategorizeResult:
    labels: List[FrameLabels] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    identity: IdentityMap = field(default_factory=IdentityMap)
    taxonomy_version: int = 0
    elapsed_s: float = 0.0
    encoder_available: bool = False

    def counts(self) -> Dict[str, Dict[str, int]]:
        ev: Dict[str, int] = {}
        su: Dict[str, int] = {}
        for l in self.labels:
            ev[l.event_leaf] = ev.get(l.event_leaf, 0) + 1
            su[l.subject] = su.get(l.subject, 0) + 1
        return {"event": ev, "subject": su}

    def to_manifest(self) -> dict:
        return {"taxonomy_version": self.taxonomy_version,
                "encoder_available": self.encoder_available,
                "elapsed_s": round(self.elapsed_s, 2),
                "identity": self.identity.to_dict(),
                "segments": [s.to_dict() for s in self.segments],
                "counts": self.counts(),
                "frames": [l.to_dict() for l in self.labels]}


def categorize_job(frames, signals, taxonomy: Optional[Taxonomy] = None,
                   scorer=None) -> CategorizeResult:
    """Label a culled job. `signals` is the per-frame FrameSignals list from the cull
    pass, positionally aligned with `frames`."""
    t0 = time.perf_counter()
    tax = taxonomy if taxonomy is not None else load_taxonomy()
    from . import embedder

    if scorer is None and embedder.enabled():
        scorer = embedder.score_images

    segments = segment_frames(frames, tax)
    imap = build_identity_map(signals, frames)
    imap = assign_bride_groom(imap, frames, scorer, tax)

    if scorer is embedder.score_images:
        seg_scores, owners = embedder.score_segments(frames, segments, tax)
    else:
        seg_scores, owners = _score_with(scorer, frames, segments, tax)

    labels = classify_job(frames, signals, segments, imap, seg_scores, owners, tax)
    res = CategorizeResult(labels=labels, segments=segments, identity=imap,
                           taxonomy_version=tax.version,
                           elapsed_s=time.perf_counter() - t0,
                           encoder_available=scorer is not None)
    log.info("categorise: %d frames, %d segments, %.1fs — %s",
             len(labels), len(segments), res.elapsed_s, res.counts()["event"])
    return res


def _score_with(scorer, frames, segments, tax):
    """Score segments with an injected scorer (tests, or a future encoder)."""
    prompts, owners = tax.event_prompts()
    out: Dict[int, object] = {}
    if scorer is None or not prompts:
        import numpy as np
        for s in segments:
            out[s.index] = np.zeros((0, len(prompts)), dtype="float32")
        return out, owners
    import numpy as np
    for s in segments:
        paths = [getattr(frames[i], "preview_path", None) for i in s.indices]
        paths = [p for p in paths if p]
        out[s.index] = (np.asarray(scorer(paths, prompts), dtype="float32") if paths
                        else np.zeros((0, len(prompts)), dtype="float32"))
    return out, owners


def apply_labels(frames, result: CategorizeResult) -> None:
    """Attach labels to frames. Writes ONE attribute and reads no cull decision."""
    for l in result.labels:
        if 0 <= l.index < len(frames):
            setattr(frames[l.index], "categories", l.to_dict())


def swap_principals(result: CategorizeResult, frames=None) -> CategorizeResult:
    """Flip bride/groom across the whole job. NO re-inference: segments keep their event
    and their dominant principal, so only the composite leaf is re-resolved."""
    from .classifier import resolve_composite
    tax = load_taxonomy()
    result.identity.swap_principals()
    swapped = {result.identity.bride_role: "bride", result.identity.groom_role: "groom"}
    for seg in result.segments:
        composite = resolve_composite(seg.event, seg.dominant_principal,
                                      result.identity, tax)
        for i in seg.indices:
            if 0 <= i < len(result.labels):
                result.labels[i].composite = composite
    for l in result.labels:
        if l.subject == "bride_portrait":
            l.subject = "groom_portrait"
        elif l.subject == "groom_portrait":
            l.subject = "bride_portrait"
    if frames is not None:
        apply_labels(frames, result)
    log.info("principals swapped -> bride=%s (%s)", result.identity.bride_role, swapped)
    return result


def write_manifest(result: CategorizeResult, out_dir: Path) -> Path:
    """Job-level categories.json, beside the existing cull manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "categories.json"
    p.write_text(json.dumps(result.to_manifest(), indent=2), encoding="utf-8")
    return p

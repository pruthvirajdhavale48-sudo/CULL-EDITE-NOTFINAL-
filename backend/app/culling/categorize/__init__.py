# app/culling/categorize/__init__.py
"""Categorisation — multi-label event/scene/subject classification for a culled job.

RUNS INSIDE THE EXISTING CULL PASS, after bucketing and before sidecar emission, and is
ADDITIVE METADATA ONLY. It reads `bucket`, star ratings and colour labels; it writes only
`Frame.categories`. A regression test asserts every cull decision is byte-identical
across a categorisation run.

Nothing here re-analyses an image: identity comes from the face embeddings `detectors.py`
already stored, timing from the `capture_epoch` ingest already read, and scene scores from
the preview JPEGs the cull pass already extracted. No CR3 is reopened.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap
from .labels import FrameClassification, Label, apply_manual
from .pipeline import ClassificationResult, classify
from .segmenter import Segment, segment_frames
from .taxonomy import Taxonomy, load as load_taxonomy

log = logging.getLogger("cullandedit.categorize")

__all__ = ["categorize_job", "apply_labels", "swap_principals", "write_manifest",
           "ClassificationResult", "FrameClassification", "Label", "apply_manual",
           "load_taxonomy", "PRINCIPAL_A", "PRINCIPAL_B"]


def categorize_job(frames, signals, taxonomy: Optional[Taxonomy] = None, scorer=None,
                   preset: Optional[str] = None,
                   manual: Optional[Dict[int, List[str]]] = None,
                   progress_cb=None) -> ClassificationResult:
    """Classify a culled job. `signals` is the per-frame FrameSignals from the cull pass
    (list or {index: signals} — both are accepted, since the service uses a dict)."""
    return classify(frames, signals, taxonomy=taxonomy, scorer=scorer, preset=preset,
                    manual=manual, progress_cb=progress_cb)


def apply_labels(frames, result: ClassificationResult) -> None:
    """Attach classifications to frames. Writes ONE attribute, reads no cull decision."""
    for fc in result.frames:
        if 0 <= fc.index < len(frames):
            setattr(frames[fc.index], "categories", fc.to_dict())


def _principal_scene_pairs(taxonomy: Taxonomy) -> Dict[str, str]:
    """{bride_scene: groom_scene} and back, derived from the taxonomy rather than hard
    coded, so a new `bride_sangeet`/`groom_sangeet` pair swaps with no code change."""
    pairs: Dict[str, str] = {}
    for ev in taxonomy.event.values():
        brides = [k for k, sc in ev.scenes.items() if sc.subject == "bride"]
        grooms = [k for k, sc in ev.scenes.items() if sc.subject == "groom"]
        if len(brides) == 1 and len(grooms) == 1:
            pairs[brides[0]] = grooms[0]
            pairs[grooms[0]] = brides[0]
    return pairs


def swap_principals(result: ClassificationResult, frames=None,
                    taxonomy: Optional[Taxonomy] = None) -> ClassificationResult:
    """Flip bride/groom across the whole job (spec section 11).

    NO re-inference and no image access: which cluster is the bride was the only thing in
    doubt, so swapping it is a pure relabel. Scene pairs come from the taxonomy.
    """
    tax = taxonomy if taxonomy is not None else load_taxonomy()
    result.identity.swap_principals()
    scene_pairs = _principal_scene_pairs(tax)
    subj_pairs = {"bride": "groom", "groom": "bride"}

    for fc in result.frames:
        for l in fc.categories:
            if l.source == "manual":
                continue                       # a user's correction is never swapped
            if l.axis == "scene" and l.key in scene_pairs:
                l.key = scene_pairs[l.key]
                l.name = tax.label_for("scene", l.key)
            elif l.axis == "subject" and l.key in subj_pairs:
                l.key = subj_pairs[l.key]
                l.name = tax.label_for("subject", l.key)
        if fc.scene in scene_pairs:
            fc.scene = scene_pairs[fc.scene]
        if fc.primary_subject in subj_pairs:
            fc.primary_subject = subj_pairs[fc.primary_subject]

    if frames is not None:
        apply_labels(frames, result)
    log.info("principals swapped -> bride is now %s", result.identity.bride_role)
    return result


def write_manifest(result: ClassificationResult, out_dir: Path) -> Path:
    """Job-level categories.json, beside the existing cull manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "categories.json"
    p.write_text(json.dumps(result.to_manifest(), indent=2), encoding="utf-8")
    return p

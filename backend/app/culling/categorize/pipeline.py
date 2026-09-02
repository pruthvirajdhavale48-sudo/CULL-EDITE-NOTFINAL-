# app/culling/categorize/pipeline.py
"""The v2 multi-label categorisation pass: Event -> Scene -> Subject -> PhotoType.

Runs on data the cull already produced — face embeddings, capture times, preview JPEGs —
and is ADDITIVE METADATA ONLY. It reads buckets, ratings and colour labels; it writes
none of them.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .identity import IdentityMap, assign_bride_groom, build_identity_map
from .labels import (FrameClassification, apply_manual, blend_context,
                     build_frame_labels, per_category, softmax_over)
from .segmenter import Segment, segment_frames
from .subjects import read_subject, sharpness_floor
from .taxonomy import Taxonomy, load as load_taxonomy

log = logging.getLogger("cullandedit.categorize.pipeline")


@dataclass
class ClassificationResult:
    frames: List[FrameClassification] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    identity: IdentityMap = field(default_factory=IdentityMap)
    preset: str = "wedding"
    taxonomy_version: int = 0
    elapsed_s: float = 0.0
    settings: Dict[str, float] = field(default_factory=dict)

    def collection_counts(self) -> Dict[str, int]:
        """Virtual collections (spec section 8): one photo in many, no duplicated files."""
        counts: Dict[str, int] = {}
        for fc in self.frames:
            for l in fc.categories:
                counts[l.name] = counts.get(l.name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def detected_events(self) -> List[dict]:
        """Spec section 12 — the events found in a mixed folder, with counts."""
        out: Dict[str, dict] = {}
        for seg in self.segments:
            if not seg.event:
                continue
            e = out.setdefault(seg.event, {"event": seg.event, "photos": 0, "segments": []})
            e["photos"] += seg.n_frames
            e["segments"].append(seg.index)
        return sorted(out.values(), key=lambda d: -d["photos"])

    def to_manifest(self) -> dict:
        return {"taxonomy_version": self.taxonomy_version, "preset": self.preset,
                "settings": dict(self.settings),
                "elapsed_s": round(self.elapsed_s, 2),
                "identity": self.identity.to_dict(),
                "segments": [s.to_dict() for s in self.segments],
                "detected_events": self.detected_events(),
                "collections": self.collection_counts(),
                "frames": [f.to_dict() for f in self.frames]}


def _seg_signals(signals, idx: int):
    if isinstance(signals, dict):
        return signals.get(idx)
    return signals[idx] if signals and idx < len(signals) else None


def classify(frames, signals, taxonomy: Optional[Taxonomy] = None, scorer=None,
             preset: Optional[str] = None,
             manual: Optional[Dict[int, List[str]]] = None,
             progress_cb=None,
             settings: Optional[Dict[str, float]] = None) -> ClassificationResult:
    """`settings` is the RESOLVED configuration for this run (project -> global ->
    taxonomy). It is passed in rather than read here so a run's configuration is
    captured once and cannot change underneath it mid-job."""
    t0 = time.perf_counter()
    tax = taxonomy if taxonomy is not None else load_taxonomy()
    from . import embedder
    if scorer is None and embedder.enabled():
        scorer = embedder.score_images

    preset = preset or tax.default_preset
    allowed = tax.events_for_preset(preset)
    thresholds = dict(tax.thresholds or {})
    ctx = dict(tax.context or {})

    # Settings override the taxonomy's values for THIS RUN only; the taxonomy file is
    # never rewritten, so its version — and therefore every cache key — is untouched.
    cfg = dict(settings or {})
    if "min_visual" in cfg:
        ctx["min_visual"] = float(cfg["min_visual"])
    if "context_weight" in cfg:
        ctx["context_weight"] = float(cfg["context_weight"])
    min_conf = float(cfg.get("min_confidence", 0.0) or 0.0)
    prominence = dict(tax.prominence or {})
    if "person_prominence" in cfg:
        prominence["primary_min_area"] = float(cfg["person_prominence"])

    segments = segment_frames(frames, tax)
    imap = build_identity_map(signals, frames)
    imap = assign_bride_groom(imap, frames, scorer, tax)

    sharp_floor = sharpness_floor(signals, float(
        prominence.get("min_sharpness_pct", 0.45)))

    # ---- EVENT: scored per segment, but only over the preset's events -------------
    ev_prompts, ev_owners = [], []
    for k in allowed:
        for p in tax.event[k].prompts:
            ev_prompts.append(p); ev_owners.append(k)

    out: List[Optional[FrameClassification]] = [None] * len(frames)
    for si, seg in enumerate(segments):
        paths = [(i, getattr(frames[i], "preview_path", None)) for i in seg.indices]
        paths = [(i, p) for i, p in paths if p]
        seg_event, seg_conf = None, 0.0
        ev_probs = None

        if scorer is not None and paths and ev_prompts:
            raw = np.asarray(scorer([p for _, p in paths], ev_prompts), dtype=np.float32)
            if raw.size:
                pc, keys = per_category(raw, ev_owners)
                ev_probs = softmax_over(pc)
                ev_probs = blend_context(ev_probs,
                                         float(ctx.get("context_weight", 0.35)),
                                         float(ctx.get("min_visual", 0.10)),
                                         int(ctx.get("neighbours", 4)))
                mean = ev_probs.mean(axis=0)
                bi = int(np.argmax(mean))
                # The global minimum is a floor ON TOP of the category's own, never a
                # replacement — raising it can only make the system more cautious, never
                # let a category through that its own floor would have rejected.
                gate = max(tax.floor_for("event", keys[bi]), min_conf)
                if mean[bi] >= gate:
                    seg_event, seg_conf = keys[bi], float(mean[bi])
        seg.event, seg.event_confidence = seg_event, seg_conf

        # ---- SCENE: scored per frame, ONLY against this event's own scenes --------
        scene_of: Dict[int, tuple] = {}
        if seg_event and scorer is not None and paths:
            sp, so = tax.scene_prompts(seg_event)
            if sp:
                raw = np.asarray(scorer([p for _, p in paths], sp), dtype=np.float32)
                if raw.size:
                    pc, skeys = per_category(raw, so)
                    probs = blend_context(softmax_over(pc),
                                          float(ctx.get("context_weight", 0.35)),
                                          float(ctx.get("min_visual", 0.10)),
                                          int(ctx.get("neighbours", 4)))
                    for row, (fi, _) in enumerate(paths):
                        bi = int(np.argmax(probs[row]))
                        scene_of[fi] = (skeys[bi], float(probs[row][bi]))

        for i in seg.indices:
            sk, sconf = scene_of.get(i, (None, 0.0))
            scene_cat = tax.scenes_of(seg_event).get(sk) if (seg_event and sk) else None
            read = read_subject(_seg_signals(signals, i), i, imap, tax, sharp_floor,
                                scene_subject=getattr(scene_cat, "subject", None),
                                prominence=prominence)
            fc = build_frame_labels(i, getattr(frames[i], "basename", "") or "",
                                    seg.index, seg_event, seg_conf, sk, sconf,
                                    read, tax, thresholds, min_confidence=min_conf)
            if manual and i in manual:
                fc = apply_manual(fc, manual[i], tax)
            out[i] = fc
        if progress_cb:
            progress_cb("classify", min(len(frames), sum(s.n_frames for s in segments[:si + 1])),
                        len(frames), "Classifying events and subjects")

    for i in range(len(frames)):
        if out[i] is None:
            out[i] = FrameClassification(index=i,
                                         basename=getattr(frames[i], "basename", "") or "")

    res = ClassificationResult(frames=out, segments=segments, identity=imap,  # type: ignore[arg-type]
                               preset=preset, taxonomy_version=tax.version,
                               settings=cfg,
                               elapsed_s=time.perf_counter() - t0)
    log.info("classify: %d frames, %d segments, %.1fs, events=%s",
             len(res.frames), len(segments), res.elapsed_s,
             [(d["event"], d["photos"]) for d in res.detected_events()])
    return res

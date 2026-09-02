# app/culling/categorize/manifest_io.py
"""Rebuild a ClassificationResult from its saved manifest.

WHY. The bride/groom swap and manual corrections happen hours after the cull, from the
review UI, in a fresh process. They must work from what is on disk — that is what makes
them free. So the manifest carries everything needed to relabel: the segments, the
principals, and every frame's labels with their axis and source.

Deliberately partial: face embeddings and scene scores are NOT restored, because nothing
downstream of a relabel needs them. That is the point.
"""
from __future__ import annotations

from typing import Optional

from .identity import IdentityMap, Principal
from .labels import FrameClassification, Label
from .pipeline import ClassificationResult
from .segmenter import Segment


def result_from_manifest(manifest: dict, taxonomy=None) -> ClassificationResult:
    ident = manifest.get("identity") or {}
    imap = IdentityMap(
        principals=[Principal(cluster_id=int(p.get("cluster_id", -1)),
                              role=p.get("role"),
                              coverage=float(p.get("coverage", 0.0)),
                              spread=float(p.get("spread", 0.0)),
                              score=float(p.get("score", 0.0)))
                    for p in ident.get("principals", [])],
        bride_role=ident.get("bride_role") or "PRINCIPAL_A",
        assignment_confidence=float(ident.get("assignment_confidence", 0.0)),
        assignment_basis=str(ident.get("assignment_basis", "restored")))

    segments = []
    for s in manifest.get("segments", []):
        seg = Segment(index=int(s.get("index", 0)),
                      indices=[int(i) for i in s.get("frame_indices", [])],
                      start_epoch=s.get("start_epoch"), end_epoch=s.get("end_epoch"))
        seg.event = s.get("event")
        seg.event_confidence = float(s.get("event_confidence", 0.0))
        seg.dominant_principal = s.get("dominant_principal")
        segments.append(seg)

    frames = []
    for f in manifest.get("frames", []):
        frames.append(FrameClassification(
            index=int(f.get("index", 0)), basename=f.get("basename", ""),
            segment=int(f.get("segment", -1)), event=f.get("event"),
            scene=f.get("scene"),
            primary_subject=f.get("primary_subject", "unknown"),
            subject_confidence=float(f.get("subject_confidence", 0.0)),
            categories=[Label(key=c.get("key", ""), name=c.get("name", ""),
                              confidence=float(c.get("confidence", 0.0)),
                              axis=c.get("axis", "subject"),
                              source=c.get("source", "auto"),
                              uncertain=bool(c.get("uncertain", False)))
                        for c in f.get("categories", [])],
            evidence=list(f.get("evidence", [])),
            manual=list(f.get("manual", []))))
    frames.sort(key=lambda x: x.index)

    return ClassificationResult(frames=frames, segments=segments, identity=imap,
                                preset=str(manifest.get("preset", "wedding")),
                                taxonomy_version=int(manifest.get("taxonomy_version", 0)))

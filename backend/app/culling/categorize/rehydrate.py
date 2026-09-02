# app/culling/categorize/rehydrate.py
"""Rebuild a CategorizeResult from its saved manifest.

WHY THIS EXISTS. The bride/groom swap must relabel a whole job "with no re-inference".
That means the swap has to work from what is already on disk, not from a live cull run —
the user flips the assignment hours later, from the review UI, in a fresh process. So the
manifest has to carry enough to re-resolve every composite label: the segments with their
event and dominant principal, the principals with their roles, and the per-frame labels.

Deliberately partial: face embeddings and scene scores are NOT restored, because nothing
downstream of a swap needs them. That is the whole point — a swap re-reads one field.
"""
from __future__ import annotations

from typing import Optional

from . import CategorizeResult
from .classifier import FrameLabels
from .identity import IdentityMap, Principal
from .segmenter import Segment


def result_from_manifest(manifest: dict) -> CategorizeResult:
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
        assignment_basis=str(ident.get("assignment_basis", "restored")),
    )

    segments = []
    for s in manifest.get("segments", []):
        seg = Segment(index=int(s.get("index", 0)),
                      indices=[int(i) for i in s.get("frame_indices", [])],
                      start_epoch=s.get("start_epoch"), end_epoch=s.get("end_epoch"))
        seg.event = s.get("event")
        seg.event_confidence = float(s.get("event_confidence", 0.0))
        seg.dominant_principal = s.get("dominant_principal")
        segments.append(seg)

    labels = []
    for f in manifest.get("frames", []):
        labels.append(FrameLabels(
            index=int(f.get("index", 0)), basename=f.get("basename", ""),
            segment=int(f.get("segment", -1)), event=f.get("event", "unsorted"),
            event_confidence=float(f.get("event_confidence", 0.0)),
            subject=f.get("subject", "unsorted"), composite=f.get("composite"),
            principals=list(f.get("principals", [])),
            n_faces=int(f.get("n_faces", 0))))
    labels.sort(key=lambda l: l.index)

    return CategorizeResult(labels=labels, segments=segments, identity=imap,
                            taxonomy_version=int(manifest.get("taxonomy_version", 0)),
                            encoder_available=bool(manifest.get("encoder_available")))

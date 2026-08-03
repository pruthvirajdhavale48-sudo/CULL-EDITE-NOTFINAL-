"""Burst / near-duplicate grouping.

A frame joins the current group when it is close to the group's anchor by ALL of:
  - perceptual-hash Hamming distance (structural similarity), AND
  - embedding cosine similarity, AND
  - capture-time proximity.

Similarity here is ONLY grouping information. It is passed to the classifier as
a duplicate-group id and NEVER used as a quality verdict (hard design rule).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .detectors import FrameSignals, hamming


@dataclass(frozen=True)
class GroupConfig:
    phash_max_hamming: int = 14        # <=14/64 bits differ -> structurally similar
    embed_min_cosine: float = 0.88     # >=0.88 cosine -> visually similar
    time_max_gap_s: float = 8.0        # near-duplicates within a few seconds
    # The TIME-only burst window: frames this close in the same lighting are the same
    # moment even when the pixels differ (a landscape↔portrait reframe). Deliberately
    # TIGHTER than time_max_gap_s so a genuinely different shot seconds later (the cake
    # after the couple portraits) is NOT swallowed and wrongly culled. Pixel-similar
    # frames still group out to the wider time_max_gap_s.
    burst_gap_s: float = 6.0
    # Scene-aware grouping: a portrait may only group with a portrait, a family shot with a
    # family shot. This can only ever SPLIT a group (adds a constraint), never merge two that
    # weren't already merging — so it's the safe direction. Default off to preserve grouping
    # until the A/B; the pipeline flips it on with the rest of the modular layer.
    scene_aware: bool = False


def _scene_of(sig: FrameSignals):
    """Scene category of a frame, cached on the signal so classify_scene runs once per frame
    even though grouping compares it repeatedly."""
    cached = getattr(sig, "_scene_cache", None)
    if cached is not None:
        return cached
    from .scene import classify_scene
    cat = classify_scene(sig)
    try:
        object.__setattr__(sig, "_scene_cache", cat)
    except Exception:
        pass
    return cat


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def group_frames(
    order: List[int],
    signals: Dict[int, FrameSignals],
    epochs: Dict[int, Optional[float]],
    clusters: Dict[int, Optional[int]],
    cfg: GroupConfig = GroupConfig(),
) -> Dict[int, int]:
    """Return {frame_index: duplicate_group_id}. `order` is capture-time order."""
    group_of: Dict[int, int] = {}
    gid = 0
    anchor: Optional[int] = None

    for idx in order:
        sig = signals[idx]
        if anchor is None:
            gid += 1
            group_of[idx] = gid
            anchor = idx
            continue

        a = signals[anchor]
        same_cluster = clusters.get(idx) == clusters.get(anchor)
        # time proximity — is the gap known, and within the burst window?
        have_time = epochs.get(idx) is not None and epochs.get(anchor) is not None
        gap = abs(epochs[idx] - epochs[anchor]) if have_time else None
        t_ok = (gap is None) or (gap <= cfg.time_max_gap_s)
        # structural + visual similarity
        ph_ok = hamming(sig.phash, a.phash) <= cfg.phash_max_hamming
        emb_ok = _cosine(sig.embedding, a.embedding) >= cfg.embed_min_cosine
        # A BURST is defined by TIME, not by matching pixels: consecutive frames a few
        # seconds apart in the same lighting are the same moment even when the photographer
        # flipped landscape↔portrait or re-framed — which changes the pixel signature
        # completely (measured: two near-identical portrait clicks scored phash 31 /
        # cosine -0.28). phash+embedding was the ONLY grouping signal on catalog culls
        # (capture time was dropped), so those bursts never grouped and every frame became
        # its own "Best shot". Now: close in time OR visually similar joins the burst; the
        # window is the Detect-Duplicates slider (`time_max_gap_s`, 5–14s). Pixels still
        # group frames that HAVE no timestamps, so nothing regresses there.
        time_burst = have_time and gap <= cfg.burst_gap_s
        similar = (time_burst or (ph_ok and emb_ok))
        # scene compatibility — a burst is one KIND of shot (portraits with portraits, etc.)
        scene_ok = True
        if cfg.scene_aware:
            scene_ok = _scene_of(sig) == _scene_of(a)

        if same_cluster and t_ok and similar and scene_ok:
            group_of[idx] = gid
            # keep the sharpest frame as the anchor to stabilize comparisons
            if sig.quality_score > a.quality_score:
                anchor = idx
        else:
            gid += 1
            group_of[idx] = gid
            anchor = idx

    return group_of

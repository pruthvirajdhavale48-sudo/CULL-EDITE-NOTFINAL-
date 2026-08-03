"""Lighting-session clustering (Module 1, step 3).

Frames are grouped into lighting sessions so WB decisions can be applied
per-cluster (cluster-median smoothing in Module 4). A new cluster starts when:
  - the capture-time gap exceeds `time_gap_seconds`, OR
  - the color-histogram distance to the running cluster mean exceeds threshold, OR
  - ISO jumps by more than `iso_jump_stops` stops (a lighting-change hint).

Lighting fingerprint = a small normalized RGB histogram of the embedded preview.
When Pillow/numpy are unavailable, clustering falls back to time-gaps only.
"""
from __future__ import annotations

import os

import logging
import math
from pathlib import Path
from typing import List, Optional

from ..config import ClusterConfig
from .job_model import Frame

log = logging.getLogger("cullandedit.clustering")

_HIST_BINS = 8  # per channel -> 8^3 unused; we use per-channel concat = 24 dims


def _try_imaging():
    try:
        import numpy as np
        from PIL import Image
        return np, Image
    except Exception:
        return None, None


def lighting_fingerprint(preview_path: Optional[str]) -> Optional[list]:
    """Normalized concatenated per-channel histogram (24 dims), or None."""
    np, Image = _try_imaging()
    if np is None or not preview_path or not Path(preview_path).exists():
        return None
    try:
        with Image.open(preview_path) as im:
            im = im.convert("RGB").resize((128, 128))
            arr = np.asarray(im, dtype="float32")
    except Exception:
        return None
    feats = []
    for c in range(3):
        h, _ = np.histogram(arr[:, :, c], bins=_HIST_BINS, range=(0, 255))
        h = h.astype("float32")
        s = h.sum()
        feats.extend((h / s).tolist() if s > 0 else h.tolist())
    return feats


def _chi_square(a: list, b: list) -> float:
    total = 0.0
    for x, y in zip(a, b):
        denom = x + y
        if denom > 1e-9:
            total += (x - y) ** 2 / denom
    return 0.5 * total


def _iso_stops(a: Optional[float], b: Optional[float]) -> float:
    if not a or not b or a <= 0 or b <= 0:
        return 0.0
    return abs(math.log2(a / b))


def cluster_frames(frames: List[Frame], cfg: ClusterConfig) -> int:
    """Assign `cluster_id` to each frame in-place. Returns number of clusters.

    Frames are processed in capture-time order (falling back to filename order).
    """
    if not frames:
        return 0

    ordered = sorted(
        frames,
        key=lambda f: (f.capture_epoch if f.capture_epoch is not None else float("inf"),
                       f.basename),
    )

    # Precompute fingerprints (may be None if imaging unavailable).
    #
    # This opens EVERY preview — measured 37 ms each, so 7,629 photos sat for ~4.7 minutes
    # on "Clustering lighting sessions" with the bar parked at 100% and no progress. The
    # fingerprints are independent, so they map across threads; order is preserved because
    # results are keyed by frame identity, not completion order.
    if len(ordered) > 64:
        from concurrent.futures import ThreadPoolExecutor
        workers = int(os.environ.get("CULLEDIT_INGEST_WORKERS",
                                     min(8, max(2, (os.cpu_count() or 4)))))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            vals = list(ex.map(lambda f: lighting_fingerprint(f.preview_path), ordered))
        fps = {id(f): v for f, v in zip(ordered, vals)}
    else:
        fps = {id(f): lighting_fingerprint(f.preview_path) for f in ordered}

    cluster_id = 0
    prev: Optional[Frame] = None
    running_fp: Optional[list] = None
    running_n = 0

    for f in ordered:
        start_new = False
        if prev is None:
            start_new = True
        else:
            # 1) time gap
            if (f.capture_epoch is not None and prev.capture_epoch is not None
                    and (f.capture_epoch - prev.capture_epoch) > cfg.time_gap_seconds):
                start_new = True
            # 2) histogram distance vs running cluster mean
            fp = fps[id(f)]
            if not start_new and fp is not None and running_fp is not None:
                if _chi_square(fp, running_fp) > cfg.hist_distance_threshold:
                    start_new = True
            # 3) ISO jump
            if not start_new and _iso_stops(f.iso, prev.iso) > cfg.iso_jump_stops:
                start_new = True

        if start_new:
            cluster_id += 1
            running_fp = fps[id(f)]
            running_n = 1 if running_fp is not None else 0
        else:
            fp = fps[id(f)]
            if fp is not None:
                if running_fp is None:
                    running_fp, running_n = fp, 1
                else:
                    running_n += 1
                    running_fp = [rf + (x - rf) / running_n for rf, x in zip(running_fp, fp)]

        f.cluster_id = cluster_id
        prev = f

    return cluster_id

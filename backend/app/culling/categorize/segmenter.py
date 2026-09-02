# app/culling/categorize/segmenter.py
"""Split a job into temporally contiguous SEGMENTS.

WHY SEGMENTS AND NOT FRAMES. A single frame is the weakest possible unit to classify an
event from: a tight shot of two hands during a haldi looks like a mehndi, and a wide shot
of a crowd looks like a reception whatever is happening. But a wedding is a sequence of
blocks separated by travel, meals and setup — and every frame inside one block belongs to
the same event. So the segment carries the event label, decided by a vote across all its
frames, and one confusing frame cannot drag its neighbours with it.

WHERE THE THRESHOLD COMES FROM. A fixed gap fails both ways: a fast-shooting photographer
covering a continuous ceremony has 3-second gaps and would never split, while a slow
documentary shooter has 5-minute gaps inside one block and would split constantly. So the
threshold is ADAPTIVE — a multiple of this job's own median inter-frame gap — with a hard
floor so a burst-heavy job cannot produce a threshold of seconds.

Capture time comes from `Frame.capture_epoch`, which `app/ingest/exif.py` fills from
DateTimeOriginal through its batched exiftool wrapper. This module never shells out.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

log = logging.getLogger("cullandedit.categorize.segmenter")

DEFAULT_GAP_MULTIPLIER = 6.0
DEFAULT_MIN_GAP_SECONDS = 1200.0        # 20 minutes, the spec's floor
DEFAULT_MIN_SEGMENT_FRAMES = 3


@dataclass
class Segment:
    """A contiguous run of frames. `indices` are positions in the ORIGINAL frame list,
    so a caller can map a segment decision back onto the job without a second sort."""
    index: int
    indices: List[int] = field(default_factory=list)
    start_epoch: Optional[float] = None
    end_epoch: Optional[float] = None
    # Filled in later by the classifier; kept here so the segment is the single
    # object that carries an event decision.
    event: Optional[str] = None
    event_confidence: float = 0.0
    dominant_principal: Optional[str] = None

    @property
    def n_frames(self) -> int:
        return len(self.indices)

    @property
    def duration_s(self) -> float:
        if self.start_epoch is None or self.end_epoch is None:
            return 0.0
        return max(0.0, float(self.end_epoch) - float(self.start_epoch))

    def to_dict(self) -> dict:
        return {"index": self.index, "n_frames": self.n_frames,
                "start_epoch": self.start_epoch, "end_epoch": self.end_epoch,
                "duration_s": round(self.duration_s, 1),
                "event": self.event,
                "event_confidence": round(float(self.event_confidence), 4),
                "dominant_principal": self.dominant_principal,
                "frame_indices": list(self.indices)}


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else float((s[mid - 1] + s[mid]) / 2.0)


def adaptive_threshold(epochs: Sequence[float],
                       gap_multiplier: float = DEFAULT_GAP_MULTIPLIER,
                       min_gap_seconds: float = DEFAULT_MIN_GAP_SECONDS) -> float:
    """median inter-frame gap * k, floored. Exposed so a caller can log what was used."""
    if len(epochs) < 2:
        return float(min_gap_seconds)
    ordered = sorted(float(e) for e in epochs)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]
    return max(float(min_gap_seconds), _median(gaps) * float(gap_multiplier))


def segment_frames(frames, taxonomy=None) -> List[Segment]:
    """Split `frames` into segments at capture-time gaps above the adaptive threshold.

    Frames without a capture time cannot be placed on the timeline. They are NOT dropped
    — every frame must survive categorisation — they are appended to the nearest preceding
    segment, or to the first segment when they precede everything. A job with no capture
    times at all yields exactly one segment holding every frame, which is the honest
    answer: no temporal information, so no temporal split.
    """
    cfg = (taxonomy.segmentation if taxonomy is not None else {}) or {}
    k = float(cfg.get("gap_multiplier", DEFAULT_GAP_MULTIPLIER))
    floor = float(cfg.get("min_gap_seconds", DEFAULT_MIN_GAP_SECONDS))
    min_frames = int(cfg.get("min_segment_frames", DEFAULT_MIN_SEGMENT_FRAMES))

    timed: List[tuple[float, int]] = []
    untimed: List[int] = []
    for i, f in enumerate(frames):
        e = getattr(f, "capture_epoch", None)
        if e is None:
            untimed.append(i)
        else:
            timed.append((float(e), i))

    if not timed:
        seg = Segment(index=0, indices=list(range(len(frames))))
        log.info("segmenter: no capture times on any frame — 1 segment of %d", len(frames))
        return [seg] if frames else []

    timed.sort(key=lambda t: (t[0], t[1]))
    thr = adaptive_threshold([e for e, _ in timed], k, floor)

    groups: List[List[tuple[float, int]]] = [[timed[0]]]
    for prev, cur in zip(timed, timed[1:]):
        if (cur[0] - prev[0]) > thr:
            groups.append([cur])
        else:
            groups[-1].append(cur)

    # A run shorter than min_segment_frames is not its own event — it is a stray or a
    # test shot. Merge it into whichever neighbour is closer in time, so it still gets a
    # label rather than becoming a one-frame segment voting only for itself.
    if min_frames > 1 and len(groups) > 1:
        merged: List[List[tuple[float, int]]] = []
        for g in groups:
            if merged and len(g) < min_frames:
                merged[-1].extend(g)
            else:
                merged.append(g)
        # A short FIRST group has no preceding neighbour; fold it forward instead.
        if len(merged) > 1 and len(merged[0]) < min_frames:
            merged[1] = merged[0] + merged[1]
            merged.pop(0)
        groups = merged

    segments: List[Segment] = []
    for gi, g in enumerate(groups):
        epochs = [e for e, _ in g]
        segments.append(Segment(index=gi, indices=[i for _, i in g],
                                start_epoch=min(epochs), end_epoch=max(epochs)))

    for i in untimed:
        target = segments[0]
        for s in segments:
            if s.start_epoch is not None and i > max(s.indices):
                target = s
        target.indices.append(i)

    for s in segments:
        s.indices.sort()

    log.info("segmenter: %d frames -> %d segments (threshold %.0fs, %d untimed)",
             len(frames), len(segments), thr, len(untimed))
    return segments

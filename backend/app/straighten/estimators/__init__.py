"""Roll estimators.

Each module here answers one question — "how far is this frame rolled?" — from one
kind of evidence, and returns an `Estimate(angle, confidence)`. They know nothing
about each other; `fuse.py` is the only thing that combines them.

Adding a new source of evidence (YOLO subject boxes, a SAM 2 mask, a learned horizon
regressor) means adding one module with that signature and one weight in
`settings.DEFAULT_WEIGHTS`. Nothing else changes.
"""
from __future__ import annotations

from . import faces, lines, pose

__all__ = ["faces", "lines", "pose"]

"""Segment — SAM2 subject segmentation for culling (spec §3, NOT for editing). Weight-gated."""
from __future__ import annotations

from .sam2 import SAM2Subject, subject_score

__all__ = ["SAM2Subject", "subject_score"]

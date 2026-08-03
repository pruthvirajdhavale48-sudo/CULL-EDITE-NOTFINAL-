"""Pose — RTMPose body/half-body/orientation (spec §2). Weight-gated."""
from __future__ import annotations

from .rtmpose import RTMPose, pose_score

__all__ = ["RTMPose", "pose_score"]

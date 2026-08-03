"""vision — additive AI-model modules for wedding culling (X10THINK).

New, independently-toggleable modules that ADD signals to the existing culling scorer without
touching InsightFace / YuNet / CLIP / classical CV / scene ranking / culling logic. Every
module defaults OFF (`vision/config.py`), so the pipeline is byte-identical until one is
enabled, and each degrades gracefully (neutral score) when its weights or libraries are absent.

Modules:
  blur/          FFT + Laplacian + gradient + edge + face/eye sharpness  -> blur_score   [works now]
  composition/   headroom/leadroom/symmetry/horizon/centering/…          -> composition_score [works now]
  clustering/    DINOv2 embeddings + HDBSCAN + NN (FAISS-swappable)       -> cluster_id, nn_distance [works now]
  scene/         SigLIP2 (so400m) scene + wedding-event classification    -> scene_type, event_type [weights: download]
  face/          OpenSeeFace (eye/gaze/blink) + SER-FIQ + FaceQNet        -> face quality [weights: gated]
  pose/          RTMPose body/half-body/orientation                       -> pose_score  [weights: gated]
  segment/       SAM2 subject segmentation / coverage / occlusion         -> subject_score [weights: gated]

`ranking/score_engine.py` fuses whichever signals are available into overall_score (0-100),
falling back to the existing quality score when nothing new is enabled.
"""
from __future__ import annotations

from .config import VisionConfig, get_config

__all__ = ["VisionConfig", "get_config"]

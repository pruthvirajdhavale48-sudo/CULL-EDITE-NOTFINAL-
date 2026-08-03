"""wb_x10 — modern multi-model white-balance pipeline (X10THINK spec).

A NEW, PARALLEL WB system: DINOv2 + SigLIP2 + face/skin + illuminant + a learnable camera
embedding, fused by a Transformer encoder into an MLP head that predicts Temperature / Tint /
Confidence. It does NOT modify or replace the shipping WB V4 — it is built alongside it and
GRADUATES to production only if it beats V4's held-out benchmark (325 K), exactly as V4 itself
graduated over V2. Default OFF.

⚠️ MEASURED CONTEXT (why this is gated, not the default): DINOv2/SigLIP2 as WB features were
measured to nearly DOUBLE held-out temperature error (444 K → 853 K). WB V4 exists because
physical features beat them. This pipeline is implemented in full per spec and MUST be measured
against V4 before it is trusted on real photos — see wb_x10/evaluation/benchmark.py.

Structure (spec §13):
  models/    dinov2, siglip2, illuminant, camera_embedding, transformer, wb_head, fusion_model
  dataset/   raw_loader, metadata, preprocessing
  training/  trainer, losses, metrics
  inference/ predict, batch_predict
  evaluation/ benchmark
"""
from __future__ import annotations

from .config import X10Config

__all__ = ["X10Config"]

"""Phase 1 — pretrained vision encoders (HF PyTorch, frozen) + fusion.

DINOv2-Large and SigLIP2-Large produce embeddings that are concatenated into one visual
feature vector. Backbones are frozen and loaded lazily; a missing backbone (not downloaded,
or torch/transformers unavailable) degrades gracefully — the fusion simply drops it and the
feature assembler still has the handcrafted + metadata features to work with.
"""
from __future__ import annotations

from .base import resolve_device
from .dinov2 import DINOv2Encoder
from .fusion import EncoderFusion
from .siglip2 import SigLIP2Encoder

__all__ = ["DINOv2Encoder", "SigLIP2Encoder", "EncoderFusion", "resolve_device"]

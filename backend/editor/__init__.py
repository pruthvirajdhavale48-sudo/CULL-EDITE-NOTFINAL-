"""editor — production AI Edit-Learning pipeline.

Predicts Lightroom *Develop parameters* directly from a RAW/preview + metadata (NOT an
image-to-image editor). Learns the photographer's style from their own catalogs and writes
the predicted recipe through the EXISTING delivery path — it never modifies the catalog
writer, culling, or the White-Balance system.

Modules (each independent, Phase 6):
  encoders/    DINOv2-Large + SigLIP2-Large HF PyTorch backbones (frozen) + fusion
  features/    metadata + handcrafted features (reuses the V4 extractor) + assembler
  regression/  per-attribute regression heads over a shared trunk
  style/       photographer-style latent encoder (auto-discovered; no manual presets)
  dataset/     catalog -> (features, develop-label) samples, with an embedding cache
  training/    losses (SmoothL1+Huber+histogram+perceptual), AMP trainer, checkpoint/resume
  inference/   RAW -> params -> delivery (defers Temperature/Tint to WB V4)
  evaluation/  metrics + benchmark reports

Everything loads lazily and runs on CPU / CUDA / Apple-Silicon (MPS) with mixed precision.
"""
from __future__ import annotations

from .config import EditorConfig, EncoderConfig, ModelConfig, TrainConfig

__all__ = ["EditorConfig", "EncoderConfig", "ModelConfig", "TrainConfig"]

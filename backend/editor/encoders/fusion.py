"""Encoder fusion — concatenate the available backbone embeddings into one visual vector.

The fusion is deliberately simple (concatenation, optionally L2-normalised per backbone), so
the regression trunk learns how to weight them. A learned attentive fusion is a later,
MEASURED upgrade — concat first, prove the backbones help, then get fancy.

Only the ENABLED and AVAILABLE encoders contribute; a backbone that isn't downloaded is
skipped and its width drops out of `dim`, so the pipeline never blocks on a missing weight.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..config import EncoderConfig
from .base import HFVisionEncoder
from .dinov2 import DINOv2Encoder
from .siglip2 import SigLIP2Encoder

log = logging.getLogger("cullandedit.editor.encoders.fusion")


class EncoderFusion:
    def __init__(self, cfg: EncoderConfig, cache_dir: Optional[Path] = None,
                 device: str = "auto"):
        self.cfg = cfg
        self._encoders: List[HFVisionEncoder] = []
        if cfg.use_dinov2:
            self._encoders.append(DINOv2Encoder(cfg.dinov2_id, device=device, amp=cfg.amp,
                                                cache_dir=cache_dir, batch_size=cfg.batch_size))
        if cfg.use_siglip2:
            self._encoders.append(SigLIP2Encoder(cfg.siglip2_id, device=device, amp=cfg.amp,
                                                 cache_dir=cache_dir, batch_size=cfg.batch_size))
        self._active: Optional[List[HFVisionEncoder]] = None

    def active_encoders(self) -> List[HFVisionEncoder]:
        """Lazily probe which backbones actually load (weights present)."""
        if self._active is None:
            self._active = [e for e in self._encoders if e.available]
            names = [e.name for e in self._active]
            log.info("active visual encoders: %s", names or "(none — handcrafted only)")
        return self._active

    @property
    def names(self) -> List[str]:
        return [e.name for e in self.active_encoders()]

    @property
    def dim(self) -> int:
        return int(sum(e.dim or 0 for e in self.active_encoders()))

    def embed(self, images: Sequence, l2norm: bool = True) -> Optional[np.ndarray]:
        """(N, sum_dim) concatenated embeddings, or None if no backbone is available."""
        encs = self.active_encoders()
        if not encs:
            return None
        parts = []
        for e in encs:
            v = e.embed(images)
            if v is None:
                return None
            if l2norm:
                v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
            parts.append(v.astype(np.float32))
        return np.concatenate(parts, axis=1)

    def embed_one(self, image, l2norm: bool = True) -> Optional[np.ndarray]:
        v = self.embed([image], l2norm=l2norm)
        return None if v is None else v[0]

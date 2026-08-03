"""Feature assembler — tabular (metadata + handcrafted) and full (visual + tabular).

`TabularExtractor` reuses the measured V4 extractor for the handcrafted/metadata families and
appends the Phase-2 extras. `FeatureAssembler` holds the visual encoder fusion too, so one call
turns a preview + metadata into (visual_embedding, tabular_vector) — the two inputs the
regression network consumes. Keeping them separate (not pre-concatenated) lets the model treat
a frozen 2048-d embedding and a ~200-d tabular vector differently, and lets the dataset cache
the expensive embedding independently of the cheap tabular features.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import EncoderConfig, FeatureConfig
from .extras import edit_extra_features

NamedVec = Tuple[np.ndarray, List[str]]


def _camera_meta(meta):
    """Accept a CameraMetadata, a dict, or None -> CameraMetadata."""
    from app.training.camera import CameraMetadata
    if meta is None or isinstance(meta, CameraMetadata):
        return meta
    d = dict(meta)
    return CameraMetadata(model=d.get("camera") or d.get("model"), lens=d.get("lens"),
                          iso=d.get("iso"), aperture=d.get("aperture"),
                          shutter=d.get("shutter"), focal=d.get("focal"))


class TabularExtractor:
    """V4 handcrafted+metadata features + Phase-2 extras -> one named vector."""

    def __init__(self, cfg: FeatureConfig, cam_reg=None, lens_reg=None):
        from app.wb.v4.config import FeatureConfig as V4Cfg
        from app.wb.v4.config import FeatureGroups
        from app.wb.v4.feature_extractor import FeatureExtractor
        v4cfg = V4Cfg(groups=FeatureGroups(), hist_bins=cfg.hist_bins,
                      include_lens=cfg.include_lens)
        self._v4 = FeatureExtractor(v4cfg, cam_reg, lens_reg)
        self.cfg = cfg
        self._names: Optional[List[str]] = None

    def extract(self, rgb: np.ndarray, meta=None) -> NamedVec:
        from app.wb.v4.dataset import _face_boxes
        boxes = _face_boxes(rgb, 0.6)
        cam_meta = _camera_meta(meta)
        parts, names = [], []
        if self.cfg.use_handcrafted or self.cfg.use_metadata:
            v, n = self._v4.extract(rgb, cam_meta, boxes)
            parts.append(v); names += n
        meta_dict = meta if isinstance(meta, dict) else {}
        ev, en = edit_extra_features(rgb, meta_dict)
        parts.append(ev); names += en
        vec = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
        self._names = names
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0), names

    def feature_names(self) -> List[str]:
        if self._names is None:
            self.extract(np.zeros((8, 8, 3), np.uint8), None)
        return list(self._names or [])

    @property
    def dim(self) -> int:
        return len(self.feature_names())


class FeatureAssembler:
    """Visual (DINOv2+SigLIP2) + tabular, for single images or batches."""

    def __init__(self, enc_cfg: EncoderConfig, feat_cfg: FeatureConfig,
                 cam_reg=None, lens_reg=None, cache_dir: Optional[Path] = None,
                 device: str = "auto"):
        from ..encoders.fusion import EncoderFusion
        self.fusion = EncoderFusion(enc_cfg, cache_dir=cache_dir, device=device)
        self.tabular = TabularExtractor(feat_cfg, cam_reg, lens_reg)

    def visual(self, images: Sequence) -> Optional[np.ndarray]:
        return self.fusion.embed(images)

    def visual_dim(self) -> int:
        return self.fusion.dim

    def tabular_dim(self) -> int:
        return self.tabular.dim

    def assemble_one(self, rgb: np.ndarray, meta=None) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """-> (visual_embedding | None, tabular_vector)."""
        vis = self.fusion.embed_one(rgb)
        tab, _ = self.tabular.extract(rgb, meta)
        return vis, tab

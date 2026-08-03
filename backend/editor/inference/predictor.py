"""EditPredictor — image(s) + metadata -> predicted develop settings.

Loads an EditorModel checkpoint and rebuilds the exact FeatureAssembler it trained with (same
encoder ids, feature config and registries). Supports single and BATCH inference and loads the
backbones lazily. White balance is owned by WB V4: `predict_develop(..., skip_wb=True)` (the
default) omits temp/tint so the shipping WB path stays authoritative.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import HF_CACHE
from ..pipeline import EditorModel

_WB_KEYS = {"temp_delta", "tint_delta"}


class EditPredictor:
    def __init__(self, model_path: str, device: str = "auto"):
        self.model = EditorModel.load(Path(model_path))
        from ..features.assembler import FeatureAssembler
        self.assembler = FeatureAssembler(
            self.model.cfg.encoder, self.model.cfg.features,
            self.model.cam_reg, self.model.lens_reg, cache_dir=HF_CACHE.parent, device=device)

    @staticmethod
    def _rgb(path_or_rgb):
        if isinstance(path_or_rgb, np.ndarray):
            return path_or_rgb
        import cv2
        bgr = cv2.imread(str(path_or_rgb))
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _dict(self, raw_row: np.ndarray, skip_wb: bool) -> Dict[str, float]:
        d = {}
        for i, name in enumerate(self.model.target_names):
            if skip_wb and name in _WB_KEYS:
                continue
            d[name] = float(raw_row[i])
        return d

    def predict_develop(self, path_or_rgb, meta=None, photog_id: int = 0,
                        skip_wb: bool = True) -> Optional[Dict[str, float]]:
        rgb = self._rgb(path_or_rgb)
        if rgb is None:
            return None
        vis, tab = self.assembler.assemble_one(rgb, meta)
        raw = self.model.predict_arrays(
            None if vis is None else vis[None], tab[None], np.array([photog_id], np.int64))
        return self._dict(raw[0], skip_wb)

    def predict_batch(self, paths: Sequence, metas: Optional[Sequence] = None,
                      photog_id: int = 0, skip_wb: bool = True) -> List[Optional[Dict[str, float]]]:
        metas = metas or [None] * len(paths)
        rgbs, tabs, idx = [], [], []
        for i, p in enumerate(paths):
            rgb = self._rgb(p)
            if rgb is None:
                continue
            tab, _ = self.assembler.tabular.extract(rgb, metas[i])
            rgbs.append(rgb); tabs.append(tab); idx.append(i)
        out: List[Optional[Dict[str, float]]] = [None] * len(paths)
        if not rgbs:
            return out
        vis = self.assembler.visual(rgbs)                # ONE batch through the backbones
        tab_mat = np.stack(tabs)
        raw = self.model.predict_arrays(vis, tab_mat,
                                        np.full(len(tabs), photog_id, np.int64))
        for k, i in enumerate(idx):
            out[i] = self._dict(raw[k], skip_wb)
        return out

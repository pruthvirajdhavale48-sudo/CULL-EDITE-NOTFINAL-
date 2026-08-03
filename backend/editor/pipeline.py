"""EditorModel — the trainable/serialisable bundle: net + input/target scalers + config +
registries + photographer list. Both the trainer and the inference predictor use it, so a
checkpoint is fully self-describing (it rebuilds its own architecture and feature layout).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import EditorConfig
from .regression.model import EditRegressor

# Reuse the measured V4 standardiser (mean/std, constant-column safe).
from app.wb.v4.model import Scaler, resolve_device


class EditorModel:
    def __init__(self, cfg: EditorConfig, target_names: List[str], tabular_names: List[str],
                 visual_dim: int, photographers: List[str], cam_reg=None, lens_reg=None,
                 net=None, tab_scaler: Optional[Scaler] = None,
                 y_scaler: Optional[Scaler] = None):
        self.cfg = cfg
        self.target_names = list(target_names)
        self.tabular_names = list(tabular_names)
        self.visual_dim = int(visual_dim)
        self.photographers = list(photographers)
        self.cam_reg = cam_reg
        self.lens_reg = lens_reg
        self.tab_scaler = tab_scaler or Scaler()
        self.y_scaler = y_scaler or Scaler()
        self.net = net

    # --- build ---
    def build(self) -> "EditorModel":
        self.net = EditRegressor(self.visual_dim, len(self.tabular_names), self.target_names,
                                 self.cfg.model, num_photographers=max(1, len(self.photographers)),
                                 style_content_dim=0)
        return self

    # --- tensor prep ---
    def _matrices(self, samples):
        tab = np.stack([s.tabular for s in samples]).astype(np.float32)
        y = np.stack([s.label for s in samples]).astype(np.float32)
        pid = np.array([s.photog_id for s in samples], dtype=np.int64)
        vis = None
        if self.visual_dim > 0:
            vis = np.stack([(s.visual if s.visual is not None else np.zeros(self.visual_dim, np.float32))
                            for s in samples]).astype(np.float32)
        return vis, tab, pid, y

    def fit_scalers(self, samples):
        _, tab, _, y = self._matrices(samples)
        self.tab_scaler.fit(tab)
        self.y_scaler.fit(y)

    def prepared(self, samples):
        """-> (visual|None, tabular_std, photog_id, y_std, y_raw) as numpy."""
        vis, tab, pid, y = self._matrices(samples)
        return vis, self.tab_scaler.transform(tab), pid, self.y_scaler.transform(y), y

    # --- fit ---
    def fit(self, train_samples, val_samples, log_dir: Optional[Path] = None,
            resume: Optional[Path] = None):
        from .training.trainer import fit_editor
        return fit_editor(self, train_samples, val_samples, log_dir=log_dir, resume=resume)

    # --- predict (raw slider units) ---
    def predict_arrays(self, visual: Optional[np.ndarray], tabular: np.ndarray,
                       photog_id: Optional[np.ndarray] = None) -> np.ndarray:
        import torch
        dev = resolve_device(self.cfg.train.device)
        self.net.eval().to(dev)
        tab = torch.from_numpy(np.ascontiguousarray(self.tab_scaler.transform(tabular), np.float32)).to(dev)
        vis = None
        if self.visual_dim > 0 and visual is not None:
            vis = torch.from_numpy(np.ascontiguousarray(visual, np.float32)).to(dev)
        pid = None
        if photog_id is not None:
            pid = torch.from_numpy(np.ascontiguousarray(photog_id, np.int64)).to(dev)
        with torch.no_grad():
            out = self.net(vis, tab, photog_id=pid).cpu().numpy()
        return self.y_scaler.inverse_transform(out).astype(np.float32)

    def predict_samples(self, samples) -> np.ndarray:
        vis, tab, pid, _ = self._matrices(samples)
        return self.predict_arrays(vis, tab, pid)

    # --- io ---
    def save(self, path: Path) -> Path:
        import torch
        path = Path(path).with_suffix(".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        reg = lambda r: (r.to_dict() if r is not None else None)  # noqa: E731
        torch.save({
            "state_dict": self.net.state_dict(), "cfg": self.cfg.to_dict(),
            "target_names": self.target_names, "tabular_names": self.tabular_names,
            "visual_dim": self.visual_dim, "photographers": self.photographers,
            "tab_mu": self.tab_scaler.mu, "tab_sd": self.tab_scaler.sd,
            "y_mu": self.y_scaler.mu, "y_sd": self.y_scaler.sd,
            "cam_reg": reg(self.cam_reg), "lens_reg": reg(self.lens_reg),
        }, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "EditorModel":
        import torch
        from app.training.camera import CameraRegistry, LensRegistry
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        cam = CameraRegistry.from_dict(ck["cam_reg"]) if ck.get("cam_reg") else None
        lens = LensRegistry.from_dict(ck["lens_reg"]) if ck.get("lens_reg") else None
        m = cls(EditorConfig.from_dict(ck["cfg"]), ck["target_names"], ck["tabular_names"],
                ck["visual_dim"], ck["photographers"], cam_reg=cam, lens_reg=lens,
                tab_scaler=Scaler(ck["tab_mu"], ck["tab_sd"]),
                y_scaler=Scaler(ck["y_mu"], ck["y_sd"]))
        m.build()
        m.net.load_state_dict(ck["state_dict"])
        return m

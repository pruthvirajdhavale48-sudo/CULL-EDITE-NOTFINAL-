"""V4 models — a PyTorch MLP (Task 1) and a Ridge adapter, behind one interface (Task 7).

`--model mlp` builds the exact architecture the spec pins down:

    Linear(F, 512) -> ReLU -> Dropout(0.2)
    Linear(512, 256) -> ReLU -> Dropout(0.2)
    Linear(256, 128) -> ReLU
    Linear(128, 2)                              # temperature, tint

`--model ridge` wraps the existing `HeteroscedasticRidge`, so the legacy linear model stays
selectable for a like-for-like A/B (this is how V4 is measured against what ships).

Both expose `predict(X) -> (N, 2)`, `save(path)`, `load(path)`, and carry their feature
names + config, so a checkpoint is self-describing. Input standardisation (mu/sd from the
training set) lives in the wrapper, not the caller — a saved model normalises its own input.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import FeatureConfig, TrainConfig


# --------------------------------------------------------------------------------------- #
class Scaler:
    """Zero-mean/unit-std standardisation, fit on training features only. A constant column
    (sd 0) is left untouched (sd->1) so it never explodes to inf."""
    def __init__(self, mu: Optional[np.ndarray] = None, sd: Optional[np.ndarray] = None):
        self.mu = mu
        self.sd = sd

    def fit(self, X: np.ndarray) -> "Scaler":
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-6] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, np.float32) - self.mu) / self.sd

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, np.float32) * self.sd + self.mu


def resolve_device(pref: str = "auto") -> str:
    """'auto' -> cuda, else mps, else cpu. An explicit choice is honoured but downgraded to
    cpu if that backend is not actually available, so a config never crashes a run."""
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return "cpu"
    if pref == "cuda" or pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if pref == "cuda":
            return "cpu"
    if pref == "mps" or pref == "auto":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if pref == "mps":
            return "cpu"
    return "cpu"


def build_mlp(in_dim: int, hidden: Tuple[int, ...], dropout: float):
    """The spec MLP, generalised over `hidden` (defaults reproduce 512->256->128). Dropout
    follows every hidden layer EXCEPT the last, matching the spec exactly."""
    import torch.nn as nn
    layers: List[nn.Module] = []
    prev = in_dim
    for i, h in enumerate(hidden):
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if i < len(hidden) - 1:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 2))                    # temperature, tint
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------------------- #
class WBModel(ABC):
    """Common surface for the CLI and the measurement tool."""
    feature_names: List[str]
    feat_cfg: FeatureConfig
    train_cfg: TrainConfig

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def save(self, path: Path) -> Path: ...
    @property
    def kind(self) -> str: return "base"


# --------------------------------------------------------------------------------------- #
class WBRidgeModel(WBModel):
    """Legacy linear baseline, wrapped so `--model ridge` matches the interface (Task 7)."""
    def __init__(self, feature_names: List[str], feat_cfg: FeatureConfig,
                 train_cfg: TrainConfig):
        self.feature_names = feature_names
        self.feat_cfg = feat_cfg
        self.train_cfg = train_cfg
        self._ridge = None

    @property
    def kind(self) -> str: return "ridge"

    def fit(self, X_tr: np.ndarray, Y_tr: np.ndarray,
            X_val: Optional[np.ndarray] = None, Y_val: Optional[np.ndarray] = None) -> dict:
        from ...training.regressor_numpy import HeteroscedasticRidge
        self._ridge = HeteroscedasticRidge(l2=self.train_cfg.ridge_l2).fit(X_tr, Y_tr)
        hist = {"epoch": [0]}
        if X_val is not None and len(X_val):
            p = self.predict(X_val)
            hist["val_temp_mae"] = [float(np.median(np.abs(p[:, 0] - Y_val[:, 0])))]
            hist["val_tint_mae"] = [float(np.median(np.abs(p[:, 1] - Y_val[:, 1])))]
        return hist

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self._ridge.predict(X)
        return np.asarray(mean, np.float32)[:, :2]

    def save(self, path: Path) -> Path:
        path = Path(path).with_suffix(".npz")
        meta = {"feature_names": self.feature_names,
                "feat_cfg": self.feat_cfg.to_dict(),
                "train_cfg": self.train_cfg.to_dict()}
        self._ridge.save(path, schema=None)
        # HeteroscedasticRidge.save writes without our sidecar; re-open to append metadata.
        d = dict(np.load(path, allow_pickle=False))
        np.savez(path, meta_json=np.array(json.dumps(meta)), **d)
        return path

    @classmethod
    def load(cls, path: Path) -> "WBRidgeModel":
        from ...training.regressor_numpy import HeteroscedasticRidge
        path = Path(path)
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
        m = cls(meta.get("feature_names", []),
                FeatureConfig.from_dict(meta.get("feat_cfg", {})),
                TrainConfig.from_dict(meta.get("train_cfg", {})))
        r = HeteroscedasticRidge(l2=float(d["l2"][0]))
        r.mu, r.sd, r.W, r.Wv = d["mu"], d["sd"], d["W"], d["Wv"]
        m._ridge = r
        return m


# --------------------------------------------------------------------------------------- #
class WBMLPModel(WBModel):
    """The MLP predictor. Owns the torch module + input scaler; training lives in
    `trainer.fit_mlp` (kept separate so the model file has no optimiser concerns)."""
    def __init__(self, feature_names: List[str], feat_cfg: FeatureConfig,
                 train_cfg: TrainConfig, scaler: Optional[Scaler] = None,
                 y_scaler: Optional[Scaler] = None, net=None,
                 cam_reg=None, lens_reg=None):
        self.feature_names = feature_names
        self.feat_cfg = feat_cfg
        self.train_cfg = train_cfg
        self.scaler = scaler or Scaler()           # input standardisation
        # Target standardisation. temp_delta is O(500 K) and tint O(10); without this the
        # Huber loss is ~50x dominated by temperature and the net never learns tint. The net
        # predicts in standardised space; `predict` inverts, so callers see real K / tint.
        self.y_scaler = y_scaler or Scaler()
        self.net = net
        self.in_dim = len(feature_names)
        # The registries the feature vector was built with. WITHOUT these, inference cannot
        # rebuild the camera one-hot at the right width and the model's input would be the
        # wrong shape — so they travel inside the checkpoint and inference reads them back.
        self.cam_reg = cam_reg
        self.lens_reg = lens_reg

    @property
    def kind(self) -> str: return "mlp"

    def build(self) -> "WBMLPModel":
        self.net = build_mlp(self.in_dim, self.train_cfg.hidden, self.train_cfg.dropout)
        return self

    def fit(self, X_tr: np.ndarray, Y_tr: np.ndarray,
            X_val: Optional[np.ndarray] = None, Y_val: Optional[np.ndarray] = None,
            log_dir: Optional[Path] = None, resume: Optional[Path] = None) -> dict:
        from .trainer import fit_mlp                      # lazy: avoids a model<->trainer cycle
        return fit_mlp(self, X_tr, Y_tr, X_val, Y_val, log_dir=log_dir, resume=resume)

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        if self.net is None:
            raise RuntimeError("model is not built/trained")
        dev = resolve_device(self.train_cfg.device)
        self.net.eval().to(dev)
        Xs = self.scaler.transform(X)
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(Xs, np.float32)).to(dev)
            out = self.net(t).cpu().numpy()
        out = self.y_scaler.inverse_transform(out)      # standardised -> real K / tint
        return np.asarray(out, np.float32)[:, :2]

    def predict_preview(self, preview_path: str, meta=None) -> Optional[np.ndarray]:
        """(temp_delta, tint_delta) for one preview image, or None if it can't be read.
        Rebuilds the feature vector with the model's OWN registries + config, so inference
        is guaranteed to match training. This is the entry point the resolver calls."""
        try:
            import cv2
            from .dataset import _face_boxes
            from .feature_extractor import FeatureExtractor
            bgr = cv2.imread(str(preview_path))
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes = _face_boxes(rgb, self.feat_cfg.face_score)
            fx = FeatureExtractor(self.feat_cfg, self.cam_reg, self.lens_reg)
            vec, _ = fx.extract(rgb, meta, boxes)
            if vec.shape[0] != self.in_dim:
                return None
            return self.predict(vec[None, :])[0]
        except Exception:                                # noqa: BLE001
            return None

    def _reg_dicts(self) -> dict:
        return {"cam_reg": self.cam_reg.to_dict() if self.cam_reg else None,
                "lens_reg": self.lens_reg.to_dict() if self.lens_reg else None}

    def save(self, path: Path) -> Path:
        import torch
        path = Path(path).with_suffix(".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.net.state_dict(),
            "feature_names": self.feature_names,
            "feat_cfg": self.feat_cfg.to_dict(),
            "train_cfg": self.train_cfg.to_dict(),
            "scaler_mu": self.scaler.mu, "scaler_sd": self.scaler.sd,
            "y_mu": self.y_scaler.mu, "y_sd": self.y_scaler.sd,
            **self._reg_dicts(),
        }, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "WBMLPModel":
        import torch
        from ...training.camera import CameraRegistry, LensRegistry
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        cam = CameraRegistry.from_dict(ckpt["cam_reg"]) if ckpt.get("cam_reg") else None
        lens = LensRegistry.from_dict(ckpt["lens_reg"]) if ckpt.get("lens_reg") else None
        m = cls(ckpt["feature_names"],
                FeatureConfig.from_dict(ckpt["feat_cfg"]),
                TrainConfig.from_dict(ckpt["train_cfg"]),
                scaler=Scaler(ckpt["scaler_mu"], ckpt["scaler_sd"]),
                y_scaler=Scaler(ckpt.get("y_mu"), ckpt.get("y_sd")),
                cam_reg=cam, lens_reg=lens)
        m.build()
        m.net.load_state_dict(ckpt["state_dict"])
        return m


# --------------------------------------------------------------------------------------- #
def make_model(feature_names: List[str], feat_cfg: FeatureConfig,
               train_cfg: TrainConfig) -> WBModel:
    """Factory for `--model {mlp,ridge}`."""
    if train_cfg.model_type == "ridge":
        return WBRidgeModel(feature_names, feat_cfg, train_cfg)
    return WBMLPModel(feature_names, feat_cfg, train_cfg).build()

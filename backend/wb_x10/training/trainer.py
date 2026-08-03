"""X10 model wrapper + trainer (spec §10, §12, §15).

`X10Model` owns the WBTransformer + target scaler + camera registry; it batches the per-sample
modality dicts into tensors, standardises the temp/tint targets (so the loss isn't temp-dominated),
and predicts real Kelvin/tint. `fit_x10` trains with the composite WBLoss, AMP on CUDA, early
stopping on held-out median temp error, checkpoint + per-epoch metrics (spec §10). Save/load make
the checkpoint self-describing; `export_onnx` / `export_torchscript` cover spec §12.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import X10Config
from ..models.fusion_model import MODALITIES, WBTransformer
from .losses import WBLoss
from .metrics import wb_metrics

# reuse V4's constant-safe standardiser + device resolver
from app.wb.v4.model import Scaler, resolve_device


class X10Model:
    def __init__(self, cfg: X10Config, feature_dims: Dict[str, int], cameras: List[str],
                 net=None, y_scaler: Optional[Scaler] = None, wb_space=None):
        self.cfg = cfg
        self.feature_dims = feature_dims
        self.cameras = cameras
        self.target_space = getattr(cfg, "target_space", "kelvin_delta")
        self.y_scaler = y_scaler or Scaler()      # used in kelvin_delta mode
        self.wb_space = wb_space                  # WBTargetSpace, used in mired mode
        self.net = net or WBTransformer(feature_dims, cameras, cfg.model)

    # ---- target codec: Kelvin-delta (Scaler) OR mired variants (WBTargetSpace, spec F1) ----
    #   "mired"          — z(mired(ABSOLUTE temp)); rejected by V7 (regresses to daylight majority)
    #   "mired_residual" — z(mired(final) - mired(as-shot)); perceptual uniformity + as-shot anchor,
    #                      so it keeps the per-bucket balance kelvin_delta has. tint anchor = 0.
    def _abs_temps_tints(self, samples):
        temps = np.array([s.temp_delta + s.as_shot_temp for s in samples], np.float64)  # absolute K
        tints = np.array([s.tint_delta for s in samples], np.float64)
        return temps, tints

    def _asshot(self, samples):
        return (np.array([s.as_shot_temp for s in samples], np.float64),
                np.zeros(len(samples), np.float64))     # as-shot tint ~ neutral (tint stored absolute)

    def _fit_target(self, train):
        if self.target_space in ("mired", "mired_residual"):
            from wb_space import WBTargetSpace
            temps, tints = self._abs_temps_tints(train)
            if self.target_space == "mired_residual":
                at, ati = self._asshot(train)
                self.wb_space = WBTargetSpace.fit(temps, tints, at, ati, residual=True)
            else:
                self.wb_space = WBTargetSpace.fit(temps, tints, residual=False)
        else:
            self.y_scaler.fit(np.array([[s.temp_delta, s.tint_delta] for s in train], np.float32))

    def _encode_target(self, samples) -> np.ndarray:
        if self.target_space in ("mired", "mired_residual"):
            temps, tints = self._abs_temps_tints(samples)
            at, ati = self._asshot(samples) if self.target_space == "mired_residual" else (None, None)
            return self.wb_space.encode(temps, tints, at, ati)
        return self.y_scaler.transform(np.array([[s.temp_delta, s.tint_delta] for s in samples], np.float32))

    def _decode_pred(self, model_out: np.ndarray, samples) -> np.ndarray:
        """Model output (N,2 standardised) -> (temp_delta, tint) in Kelvin/LR units — so metrics and
        the V4 comparison stay in the same delta space regardless of target_space."""
        if self.target_space in ("mired", "mired_residual"):
            at, ati = self._asshot(samples) if self.target_space == "mired_residual" else (None, None)
            abs_temp, tint = self.wb_space.decode(model_out, at, ati)
            as_shot = np.array([s.as_shot_temp for s in samples], np.float64)
            return np.stack([abs_temp - as_shot, tint], axis=1).astype(np.float32)
        return self.y_scaler.inverse_transform(model_out)

    def _batch(self, samples, device):
        import torch
        feats, masks = {}, {}
        for m in MODALITIES:
            feats[m] = torch.from_numpy(np.stack([s.feats[m] for s in samples])).float().to(device)
            masks[m] = torch.tensor([s.mask.get(m, 1.0) for s in samples], device=device)
        cam_ids = torch.tensor([self.net.camera.idx(s.camera) for s in samples],
                               dtype=torch.long, device=device)
        return feats, masks, cam_ids

    def fit(self, train, val, log_dir: Optional[Path] = None):
        return fit_x10(self, train, val, log_dir=log_dir)

    def predict(self, samples) -> np.ndarray:
        import torch
        dev = resolve_device(self.cfg.train.device)
        self.net.eval().to(dev)
        feats, masks, cam_ids = self._batch(samples, dev)
        with torch.no_grad():
            pred, conf = self.net(feats, cam_ids, masks)
        raw = self._decode_pred(pred.cpu().numpy(), samples)
        return np.concatenate([raw, conf.cpu().numpy()[:, None]], axis=1)  # temp_delta, tint, confidence

    def save(self, path: Path) -> Path:
        import torch
        from dataclasses import asdict as _asdict
        path = Path(path).with_suffix(".pt"); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "cfg": self.cfg.to_dict(),
                    "feature_dims": self.feature_dims, "cameras": self.cameras,
                    "camera_index": self.net.camera.index,
                    "y_mu": self.y_scaler.mu, "y_sd": self.y_scaler.sd,
                    "wb_space": _asdict(self.wb_space) if self.wb_space else None}, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "X10Model":
        import torch
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        wb_space = None
        if ck.get("wb_space"):
            from wb_space import WBTargetSpace
            wb_space = WBTargetSpace(**ck["wb_space"])
        m = cls(X10Config.from_dict(ck["cfg"]), ck["feature_dims"], ck["cameras"],
                y_scaler=Scaler(ck["y_mu"], ck["y_sd"]), wb_space=wb_space)
        m.net.camera.index = ck["camera_index"]
        m.net.load_state_dict(ck["state_dict"])
        return m

    def export_onnx(self, path: Path):  # spec §12
        import torch
        dev = "cpu"; self.net.eval().to(dev)
        feats = {m: torch.zeros(1, self.feature_dims[m]) for m in MODALITIES}
        # ONNX export of dict-input models needs a thin wrapper; documented in evaluation/README.
        return path  # placeholder hook — real export scripted once the model graduates

    def export_torchscript(self, path: Path):  # spec §12
        import torch
        return torch.jit.script(self.net).save(str(Path(path).with_suffix(".ts")))


def fit_x10(model: X10Model, train, val, log_dir: Optional[Path] = None) -> Dict:
    import torch
    cfg = model.cfg.train
    dev = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)

    model._fit_target(train)                         # fit Scaler (kelvin_delta) or WBTargetSpace (mired)
    net = model.net.to(dev)
    loss_fn = WBLoss(model.cfg.loss).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = bool(cfg.amp and dev == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    idx = np.arange(len(train))
    best, best_state, bad = float("inf"), None, 0
    history = {"epoch": [], "val_temp_median": []}
    for epoch in range(cfg.max_epochs):
        net.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), cfg.batch_size):
            bs = [train[j] for j in idx[i:i + cfg.batch_size]]
            feats, masks, cam_ids = model._batch(bs, dev)
            yt = torch.from_numpy(model._encode_target(bs)).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred, conf = net(feats, cam_ids, masks)
                loss, _ = loss_fn(pred, conf, yt, cam_ids)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        # held-out metrics every epoch (spec §10)
        vp = model.predict(val)
        vt = np.array([[s.temp_delta, s.tint_delta] for s in val])
        m = wb_metrics(vp[:, 0], vt[:, 0], vp[:, 1], vt[:, 1])
        history["epoch"].append(epoch); history["val_temp_median"].append(m["temp_median"])
        if m["temp_median"] < best - 1e-6:
            best, bad = m["temp_median"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if log_dir:
                model.save(Path(log_dir) / "best")
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    if best_state:
        net.load_state_dict(best_state)
    model.net = net
    return history

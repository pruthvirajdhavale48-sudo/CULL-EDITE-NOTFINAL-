"""Production style regressor — ConvNeXt-Tiny backbone + heteroscedastic heads.

DECIDED ARCHITECTURE (do not substitute ViT/DINOv2/SigLIP/EfficientNet):
  backbone : ConvNeXt-Tiny (torchvision)
  heads    : heteroscedastic regression (mean + log-variance) for
             {temp_delta, tint_delta, exposure}, delta-from-as-shot for WB.
             + a separate crop-prediction head (top,left,bottom,right,angle).

The WB heads regress a DELTA relative to the camera's as-shot values (the
as-shot anchor is concatenated to the pooled features), never absolute Kelvin.

This module imports torch lazily; when torch is unavailable the caller uses
regressor_numpy.HeteroscedasticRidge instead. Trained weights export to ONNX
via `export_onnx()` and are then loaded through model_zoo like every other model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


def _group_sizes():
    """Ordered (group, size) so concatenated head outputs match TARGET_NAMES."""
    from .develop_params import PARAMS
    order, sizes = [], {}
    for p in PARAMS:
        if p.group not in sizes:
            order.append(p.group); sizes[p.group] = 0
        sizes[p.group] += 1
    return [(g, sizes[g]) for g in order]


def build_model():
    """Vision-encoder + FUSION network + per-attribute heads.

    Mirrors the Imagen/Aftershoot design: one shared feature vector feeds several
    specialised heads (WB, tone, presence, curve, calibration) that together
    predict EVERY Lightroom slider, plus a crop head. Heteroscedastic (mean +
    log-variance) throughout. Backbone stays ConvNeXt-Tiny (decided); a DINOv2/
    SigLIP2 encoder can be swapped in via encoders.py without changing the heads.
    """
    import torch
    import torch.nn as nn
    import torchvision

    class GaussianHead(nn.Module):
        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU())
            self.mean = nn.Linear(in_dim, out_dim)
            self.logvar = nn.Linear(in_dim, out_dim)

        def forward(self, x):
            h = self.body(x)
            return self.mean(h), self.logvar(h)

    class StyleFusionRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.convnext_tiny(weights=None)
            self.features = net.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = 768
            fused = feat_dim + 2  # + as-shot anchor (temp, tint) for WB delta design
            self.trunk = nn.Sequential(nn.Flatten(), nn.LayerNorm(feat_dim))
            # Fusion network shared by every head.
            self.fusion = nn.Sequential(nn.Linear(fused, 512), nn.GELU(), nn.LayerNorm(512))
            self.groups = _group_sizes()
            self.heads = nn.ModuleList([GaussianHead(512, n) for _, n in self.groups])
            self.crop_head = nn.Linear(512, 5)

        def forward(self, img, as_shot):
            f = self.trunk(self.pool(self.features(img)))
            z = self.fusion(torch.cat([f, as_shot], dim=1))
            means, logvars = [], []
            for head in self.heads:
                m, lv = head(z)
                means.append(m); logvars.append(lv)
            mean = torch.cat(means, dim=1)       # ordered as TARGET_NAMES
            logvar = torch.cat(logvars, dim=1)
            crop = torch.sigmoid(self.crop_head(z))
            return mean, logvar, crop

    return StyleFusionRegressor()


def heteroscedastic_loss(mean, logvar, target):
    """Negative log-likelihood of a Gaussian with predicted mean & log-variance."""
    import torch
    inv_var = torch.exp(-logvar)
    return (0.5 * (inv_var * (target - mean) ** 2 + logvar)).mean()


def export_onnx(model, out_path: Path) -> Optional[Path]:
    """Export a trained StyleRegressor to ONNX (image + as_shot inputs)."""
    if not torch_available():
        return None
    import torch
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_as_shot = torch.zeros(1, 2)
    torch.onnx.export(
        model, (dummy_img, dummy_as_shot), str(out_path),
        input_names=["image", "as_shot"],
        output_names=["mean", "logvar", "crop"],
        dynamic_axes={"image": {0: "n"}, "as_shot": {0: "n"}},
        opset_version=17,
    )
    return out_path

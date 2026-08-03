"""Composite loss for slider regression (Phase 4).

Components (all on STANDARDISED targets for scale-stability), weighted by TrainConfig:
  - smooth_l1 / huber : the primary regression objective (robust to the occasional wild edit).
  - histogram         : a batch-level 1-D Wasserstein (sorted-values L1) per slider, so the
                        model reproduces the photographer's DISTRIBUTION of each slider — this
                        is what stops it collapsing every prediction toward the mean.
  - perceptual        : a perceptually-weighted L1 that up-weights the sliders a viewer notices
                        most (exposure, contrast, WB, saturation, tone). NOTE: a TRUE image-space
                        perceptual loss needs a renderer + pixels in the loop, which contradicts
                        the parametric / non-image-to-image design; this is the parameter-space
                        proxy. Default weight 0 — enabled only if MEASURED to help.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Sliders a viewer is most sensitive to -> higher perceptual weight.
_PERCEPTUAL_SALIENT = {
    "temp_delta": 2.0, "tint_delta": 1.5, "exposure": 2.0, "contrast": 1.5,
    "highlights": 1.2, "shadows": 1.2, "whites": 1.0, "blacks": 1.0,
    "vibrance": 1.5, "saturation": 1.5, "clarity": 1.0, "dehaze": 1.0,
}


class CombinedLoss(nn.Module):
    def __init__(self, target_names: List[str], w_smoothl1: float = 1.0, w_huber: float = 0.5,
                 w_histogram: float = 0.0, w_perceptual: float = 0.0, huber_delta: float = 1.0):
        super().__init__()
        self.w = dict(smoothl1=w_smoothl1, huber=w_huber, histogram=w_histogram,
                      perceptual=w_perceptual)
        self.huber_delta = huber_delta
        pw = torch.tensor([_PERCEPTUAL_SALIENT.get(n, 0.5) for n in target_names],
                          dtype=torch.float32)
        self.register_buffer("perc_w", pw / pw.mean())

    def forward(self, pred: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        parts: Dict[str, torch.Tensor] = {}
        if self.w["smoothl1"]:
            parts["smoothl1"] = F.smooth_l1_loss(pred, target)
        if self.w["huber"]:
            parts["huber"] = F.huber_loss(pred, target, delta=self.huber_delta)
        if self.w["histogram"]:
            # 1-D Wasserstein per slider = L1 of sorted values (batch must be > 1).
            ps, _ = torch.sort(pred, dim=0)
            ts, _ = torch.sort(target, dim=0)
            parts["histogram"] = (ps - ts).abs().mean()
        if self.w["perceptual"]:
            parts["perceptual"] = ((pred - target).abs() * self.perc_w.to(pred.device)).mean()
        total = sum(self.w[k] * v for k, v in parts.items())
        if not isinstance(total, torch.Tensor):
            total = torch.zeros((), device=pred.device, requires_grad=True)
        return total, {k: float(v.detach()) for k, v in parts.items()}

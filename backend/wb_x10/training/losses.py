"""Composite WB loss (spec §10).

  huber              — robust regression on the standardised temp/tint targets.
  confidence         — the predicted confidence must TRACK the actual error: its target is
                       exp(-|standardised error|), so a frame the model got right should be
                       confident and a frame it got wrong should not (calibration signal).
  temperature_reg    — penalise large temperature MOVES, so the model corrects only when it
                       should (matches the project's finding that over-correction hurts WB).
  camera_consistency — frames from the SAME camera should predict CONSISTENTLY; penalise the
                       within-camera variance of the prediction, so one body doesn't get a
                       scattered WB across a shoot.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig


class WBLoss(nn.Module):
    def __init__(self, cfg: Optional[LossConfig] = None):
        super().__init__()
        self.cfg = cfg or LossConfig()

    def forward(self, pred: torch.Tensor, conf: torch.Tensor, target: torch.Tensor,
                camera_ids: Optional[torch.Tensor] = None):
        c = self.cfg
        err = pred - target                                  # standardised
        parts: Dict[str, torch.Tensor] = {}
        parts["huber"] = F.huber_loss(pred, target, delta=c.huber_delta)

        # confidence tracks correctness
        with torch.no_grad():
            conf_target = torch.exp(-err.abs().mean(dim=1))
        parts["confidence"] = F.mse_loss(conf, conf_target)

        # temperature regularisation — discourage large temp moves (col 0)
        parts["temp_reg"] = (pred[:, 0] ** 2).mean()

        # camera consistency — within-camera prediction variance
        if camera_ids is not None and c.w_camera_consistency > 0:
            cc = torch.zeros((), device=pred.device)
            n = 0
            for cam in torch.unique(camera_ids):
                m = camera_ids == cam
                if int(m.sum()) > 1:
                    cc = cc + pred[m].var(dim=0).mean()
                    n += 1
            parts["camera_consistency"] = cc / max(1, n)
        else:
            parts["camera_consistency"] = torch.zeros((), device=pred.device)

        total = (c.w_huber * parts["huber"] + c.w_confidence * parts["confidence"]
                 + c.w_temp_reg * parts["temp_reg"]
                 + c.w_camera_consistency * parts["camera_consistency"])
        return total, {k: float(v.detach()) for k, v in parts.items()}

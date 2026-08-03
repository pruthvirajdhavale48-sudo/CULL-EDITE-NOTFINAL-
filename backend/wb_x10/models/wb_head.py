"""MLP prediction head (spec §9): fused vector -> Temperature, Tint, Confidence.

Temperature/Tint are regressed in a STANDARDISED space (the trainer fits the scaler); the head
also emits a confidence logit in [0,1]. `blend_with_camera` (spec §9) uses that confidence to pull
a low-confidence prediction back toward the camera's own as-shot WB, so an uncertain model makes a
gentle correction rather than an aggressive wrong one.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class WBHead(nn.Module):
    """Shared trunk → regression + confidence. With `separate_heads=True` (spec: "predict
    Temperature and Tint with two separate regression heads") the trunk still shares the fused
    representation, but Temperature and Tint each get their OWN sub-MLP so one target's gradients
    don't dominate the other — Tint is a much smaller-magnitude signal than Temperature and tends
    to get swamped by a single shared linear. Default off so the in-flight 2-split validation and
    the shared-head architecture stay directly comparable; flip on to A/B."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.1,
                 separate_heads: bool = False):
        super().__init__()
        self.separate_heads = separate_heads
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU())
        h2 = hidden // 2
        if separate_heads:
            def _head():
                return nn.Sequential(nn.Linear(h2, h2 // 2), nn.GELU(), nn.Linear(h2 // 2, 1))
            self.temp_head = _head()                 # Temperature (standardised)
            self.tint_head = _head()                 # Tint (standardised)
        else:
            self.reg = nn.Linear(h2, 2)              # temp, tint (standardised) — shared
        self.conf = nn.Linear(h2, 1)                 # confidence logit

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(z)
        if self.separate_heads:
            reg = torch.cat([self.temp_head(h), self.tint_head(h)], dim=-1)
        else:
            reg = self.reg(h)
        return reg, torch.sigmoid(self.conf(h)).squeeze(-1)


def blend_with_camera(pred_temp: float, pred_tint: float, confidence: float,
                      as_shot_temp: float, as_shot_tint: float = 0.0,
                      conf_floor: float = 0.35) -> Tuple[float, float]:
    """Spec §9: below `conf_floor` blend toward the camera's as-shot WB by (1 - confidence)."""
    c = max(0.0, min(1.0, confidence))
    if c >= conf_floor:
        return pred_temp, pred_tint
    a = c / conf_floor                                # 0..1 as confidence approaches the floor
    return (a * pred_temp + (1 - a) * as_shot_temp,
            a * pred_tint + (1 - a) * as_shot_tint)

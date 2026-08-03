"""EditRegressor — the full Phase-3 network.

    [DINOv2+SigLIP2 visual embedding] ┐
    [metadata + handcrafted tabular ] ┼─ concat ─> shared trunk ─> per-attribute heads ─> sliders
    [photographer style latent      ] ┘

The trunk is an MLP with LayerNorm + dropout; there is one `RegressionHead` per Develop
parameter (order = `develop_params.TARGET_NAMES`). Targets are predicted in a standardised
space (the trainer fits the scaler); `denormalise` turns them back into slider units.

A missing visual backbone is fine — `visual_dim` is 0 and the trunk runs on tabular+style
alone, so the model trains and predicts with or without DINOv2/SigLIP2 downloaded.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..style.encoder import StyleEncoder
from .heads import RegressionHead


class EditRegressor(nn.Module):
    def __init__(self, visual_dim: int, tabular_dim: int, target_names: List[str],
                 cfg: ModelConfig, num_photographers: int = 1,
                 style_content_dim: int = 0):
        super().__init__()
        self.visual_dim = int(visual_dim)
        self.tabular_dim = int(tabular_dim)
        self.target_names = list(target_names)
        self.cfg = cfg

        self.style = StyleEncoder(mode=cfg.style_from, num_photographers=num_photographers,
                                  content_dim=style_content_dim, style_dim=cfg.style_dim)

        in_dim = self.visual_dim + self.tabular_dim + cfg.style_dim
        trunk: List[nn.Module] = []
        prev = in_dim
        for h in cfg.trunk_hidden:
            trunk += [nn.Linear(prev, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(cfg.dropout)]
            prev = h
        self.trunk = nn.Sequential(*trunk)
        self.trunk_out = prev
        self.heads = nn.ModuleList(
            [RegressionHead(prev, cfg.head_hidden, 1) for _ in self.target_names])

    def forward(self, visual: Optional[torch.Tensor], tabular: torch.Tensor,
                photog_id: Optional[torch.Tensor] = None,
                agg_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = tabular.shape[0]
        style = self.style(photog_id=photog_id, agg_feat=agg_feat, batch=b)
        parts = [tabular, style]
        if self.visual_dim > 0:
            if visual is None:
                visual = torch.zeros(b, self.visual_dim, device=tabular.device, dtype=tabular.dtype)
            parts.insert(0, visual)
        z = self.trunk(torch.cat(parts, dim=1))
        return torch.cat([h(z) for h in self.heads], dim=1)   # (B, n_targets), standardised

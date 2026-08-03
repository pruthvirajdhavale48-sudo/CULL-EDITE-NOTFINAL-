"""Style encoder module.

`StyleEncoder(mode, num_photographers, content_dim, style_dim)` maps either a photographer id
(embedding table) or a photographer-level aggregate feature (content MLP) to a `style_dim`
latent. The regression network concatenates this latent into its trunk input, so the recipe is
conditioned on *whose* style to apply. With one photographer the latent collapses to a single
learned style — exactly the "discover my style automatically" case — while the architecture
still separates any number of photographers.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class StyleEncoder(nn.Module):
    def __init__(self, mode: str = "content", num_photographers: int = 1,
                 content_dim: int = 0, style_dim: int = 64):
        super().__init__()
        self.mode = mode
        self.style_dim = style_dim
        self.num_photographers = max(1, num_photographers)
        # id-mode: a learned latent per photographer.
        self.table = nn.Embedding(self.num_photographers, style_dim)
        nn.init.normal_(self.table.weight, std=0.02)
        # content-mode: aggregate feature -> latent (few-shot / unseen-photographer capable).
        self.content = None
        if content_dim > 0:
            self.content = nn.Sequential(
                nn.Linear(content_dim, 256), nn.GELU(),
                nn.LayerNorm(256), nn.Linear(256, style_dim))

    def forward(self, photog_id: Optional[torch.Tensor] = None,
                agg_feat: Optional[torch.Tensor] = None,
                batch: Optional[int] = None) -> torch.Tensor:
        """-> (B, style_dim). Uses content-mode when an aggregate feature is given and the
        content head exists; otherwise the id embedding; otherwise a zero style (unconditioned)."""
        if self.mode == "content" and self.content is not None and agg_feat is not None:
            return self.content(agg_feat)
        if photog_id is not None:
            return self.table(photog_id.clamp(0, self.num_photographers - 1))
        b = batch or (agg_feat.shape[0] if agg_feat is not None else 1)
        dev = self.table.weight.device
        return self.table(torch.zeros(b, dtype=torch.long, device=dev))

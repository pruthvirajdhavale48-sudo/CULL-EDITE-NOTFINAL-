"""Per-attribute regression head.

One small MLP per Develop parameter (Phase 3: "each output should have its own regression
head"). Sharing the trunk keeps most capacity common while each head specialises its slider —
so, e.g., the Dehaze head can weight the haze/illuminant features that Saturation ignores.
"""
from __future__ import annotations

import torch.nn as nn


class RegressionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 1, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

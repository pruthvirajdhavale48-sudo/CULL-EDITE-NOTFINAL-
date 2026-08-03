"""Transformer fusion encoder (spec §8).

Each modality (DINOv2, SigLIP2, camera, metadata, skin, illuminant) is projected to a common
`token_dim` and treated as ONE token; a learnable [FUSE] token is prepended and its output is the
fused representation. 4 layers, 8 heads, LayerNorm + residual + dropout (all per spec). A per-
modality presence MASK lets a missing modality (e.g. no face detected → no skin token) drop out
of attention instead of injecting zeros.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class ModalityProjector(nn.Module):
    """Project each named modality's raw feature vector to `token_dim`."""
    def __init__(self, dims: Dict[str, int], token_dim: int):
        super().__init__()
        self.proj = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(d, token_dim), nn.LayerNorm(token_dim), nn.GELU())
            for name, d in dims.items() if d > 0})
        self.names: List[str] = list(self.proj.keys())
        self.token_dim = token_dim

    def forward(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """-> (B, n_modalities, token_dim), in a fixed name order."""
        toks = [self.proj[n](feats[n]) for n in self.names]
        return torch.stack(toks, dim=1)


class FusionTransformer(nn.Module):
    def __init__(self, dims: Dict[str, int], token_dim: int = 256, n_layers: int = 4,
                 n_heads: int = 8, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.projector = ModalityProjector(dims, token_dim)
        self.fuse_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        nn.init.normal_(self.fuse_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=token_dim * ff_mult,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(token_dim)
        self.out_dim = token_dim

    def forward(self, feats: Dict[str, torch.Tensor],
                masks: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        tokens = self.projector(feats)                       # (B, M, D)
        b = tokens.shape[0]
        fuse = self.fuse_token.expand(b, -1, -1)             # (B, 1, D)
        seq = torch.cat([fuse, tokens], dim=1)               # (B, 1+M, D)
        key_padding = None
        if masks is not None:
            # True = ignore. The [FUSE] token is never masked.
            present = torch.stack([masks[n] for n in self.projector.names], dim=1)  # (B, M) 1=present
            pad = torch.cat([torch.ones(b, 1, device=seq.device), present], dim=1)
            key_padding = (pad < 0.5)
        z = self.encoder(seq, src_key_padding_mask=key_padding)
        return self.norm(z[:, 0])                            # fused [FUSE] token

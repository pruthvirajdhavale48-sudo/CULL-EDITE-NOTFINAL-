"""WBTransformer — the full wb_x10 model (spec §8 fusion + §9 head).

    feature dict  ──► per-modality projection ─┐
    camera_ids   ──► CameraEmbedding ──────────┼─► FusionTransformer ─► WBHead ─► temp/tint/conf
                                               ┘
Modalities: dinov2, siglip2, metadata, skin, illuminant (raw feature vectors) + a learnable
camera token. A missing modality is masked out of attention. The regression output is in the
trainer's standardised target space; `denorm` maps it back to Kelvin / tint.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from .camera_embedding import CameraEmbedding
from .transformer import FusionTransformer
from .wb_head import WBHead

# The non-camera modalities the fusion sees, in order. Camera is added as its own token.
MODALITIES = ("dinov2", "siglip2", "metadata", "skin", "illuminant")


class WBTransformer(nn.Module):
    def __init__(self, feature_dims: Dict[str, int], camera_models: List[str],
                 cfg: Optional[ModelConfig] = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        self.camera = CameraEmbedding(camera_models, dim=cfg.camera_embed_dim)
        dims = {m: int(feature_dims.get(m, 0)) for m in MODALITIES}
        dims["camera"] = cfg.camera_embed_dim
        self.fusion = FusionTransformer(dims, token_dim=cfg.token_dim, n_layers=cfg.n_layers,
                                        n_heads=cfg.n_heads, ff_mult=cfg.ff_mult,
                                        dropout=cfg.dropout)
        self.head = WBHead(self.fusion.out_dim, hidden=cfg.head_hidden, dropout=cfg.dropout,
                           separate_heads=getattr(cfg, "separate_heads", False))
        self.modality_dims = dims

    def forward(self, feats: Dict[str, torch.Tensor], camera_ids: torch.Tensor,
                masks: Optional[Dict[str, torch.Tensor]] = None):
        f = dict(feats)
        f["camera"] = self.camera(camera_ids)                # (B, 64) camera token
        if masks is not None:
            masks = dict(masks)
            masks.setdefault("camera", torch.ones(camera_ids.shape[0], device=camera_ids.device))
        pred, conf = self.head(self.fusion(f, masks))
        return pred, conf                                    # pred: (B,2) standardised; conf: (B,)

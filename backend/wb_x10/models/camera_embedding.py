"""Learnable camera embedding (spec §3).

Maps a camera model string to a 64-d learned vector. An UNKNOWN camera maps to a dedicated
generic slot (index 0), so a body the model never trained on still gets a defined embedding
rather than a crash. New cameras can be added WITHOUT retraining the whole model: append the
model to the registry and grow the embedding table, copying the old rows (see `expand`) — the
existing weights are preserved and only the new row is learned.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

_GENERIC = "<generic>"


class CameraEmbedding(nn.Module):
    def __init__(self, camera_models: Optional[List[str]] = None, dim: int = 64):
        super().__init__()
        models = [_GENERIC] + sorted({(m or "").strip().lower()
                                      for m in (camera_models or []) if m and str(m).strip()})
        self.index: Dict[str, int] = {m: i for i, m in enumerate(models)}
        self.dim = dim
        self.table = nn.Embedding(len(models), dim)
        nn.init.normal_(self.table.weight, std=0.02)

    @property
    def num_cameras(self) -> int:
        return self.table.num_embeddings

    def idx(self, camera_model: Optional[str]) -> int:
        return self.index.get((camera_model or "").strip().lower(), 0)  # 0 = generic/unknown

    def forward(self, camera_ids: torch.Tensor) -> torch.Tensor:
        return self.table(camera_ids.clamp(0, self.num_cameras - 1))

    def encode(self, camera_models: List[Optional[str]], device="cpu") -> torch.Tensor:
        ids = torch.tensor([self.idx(m) for m in camera_models], dtype=torch.long, device=device)
        return self.forward(ids)

    @torch.no_grad()
    def expand(self, new_models: List[str]) -> None:
        """Add cameras without retraining: grow the table, keep every existing row, init the new
        rows small. Call before fine-tuning on data that includes a new body."""
        add = [m.strip().lower() for m in new_models
               if m and m.strip().lower() not in self.index]
        if not add:
            return
        old_w = self.table.weight.data
        new = nn.Embedding(self.num_cameras + len(add), self.dim)
        nn.init.normal_(new.weight, std=0.02)
        new.weight.data[: old_w.shape[0]] = old_w
        for j, m in enumerate(add):
            self.index[m] = old_w.shape[0] + j
        self.table = new

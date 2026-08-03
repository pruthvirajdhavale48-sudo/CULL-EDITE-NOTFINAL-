"""SigLIP2 scene features (spec §5) — reuses the project's SigLIP2 so400m scene encoder.

Returns a vector of scene/lighting affinities (Indoor/Outdoor/Church/Reception/Dance/Sunset/
Golden-hour/Flash/Window/LED/Bride-portrait/Group) — the sigmoid similarities SigLIP2 already
produces for the scene + event label banks. These are concatenated with DINOv2 in fusion.
Graceful: None when unavailable → masked out.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# The scene affinities the WB pipeline cares about (spec §5). We reuse the scene module's banks.
_WB_SCENE_LABELS = ["Indoor", "Outdoor", "Ceremony", "Reception", "Dance", "Decor",
                    "Venue", "Couple Portrait", "Group", "Detail Shot"]


class SigLIP2Features:
    def __init__(self, model_id: str = "google/siglip2-so400m-patch14-384", device: str = "auto"):
        from vision.scene.siglip2 import SigLIP2Scene
        self._m = SigLIP2Scene(model_id=model_id, device=device)

    @property
    def available(self) -> bool:
        return self._m.available

    @property
    def dim(self) -> int:
        return len(_WB_SCENE_LABELS)

    def embed(self, images: Sequence) -> Optional[np.ndarray]:
        if not self._m.available:
            return None
        out = []
        for r in self._m.classify_batch(list(images)):
            out.append([float(r.scene_scores.get(lbl, 0.0)) for lbl in _WB_SCENE_LABELS])
        return np.asarray(out, dtype=np.float32) if out else None

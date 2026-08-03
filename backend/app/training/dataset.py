"""Training dataset assembly + leakage-safe split BY SHOOT CLUSTER.

Never split per-frame randomly (frames within a shoot are correlated -> leakage).
We split whole clusters (folder_key) into train/val.

Each sample carries the ConvNeXt/ViT features, the as-shot WB anchor, and a
`values` dict of EVERY develop slider we learn (see develop_params.TARGET_NAMES):
WB temp/tint are stored as a DELTA from as-shot; all other sliders are absolute.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..config import GLOBAL_SEED
from .develop_params import TARGET_NAMES


@dataclass
class Sample:
    basename: str
    cluster_key: str
    features: np.ndarray
    as_shot_temp: float
    as_shot_tint: float
    values: Dict[str, float]          # target_name -> value (WB as delta)
    crop: Optional[dict] = None
    # Body and lens this frame was shot on. `camera` drives the camera-wise slice of the
    # WB benchmark; both let an experiment re-encode the one-hots from CACHED features
    # without decoding pixels again. Optional and defaulted so every existing constructor
    # call keeps working unchanged.
    camera: Optional[str] = None
    lens: Optional[str] = None

    # Back-compat convenience accessors.
    @property
    def temp_delta(self) -> float: return float(self.values.get("temp_delta", 0.0))
    @property
    def tint_delta(self) -> float: return float(self.values.get("tint_delta", 0.0))
    @property
    def exposure(self) -> float: return float(self.values.get("exposure", 0.0))


@dataclass
class SplitData:
    train: List[Sample] = field(default_factory=list)
    val: List[Sample] = field(default_factory=list)

    def X(self, which: str) -> np.ndarray:
        rows = self.train if which == "train" else self.val
        return np.stack([s.features for s in rows]) if rows else np.zeros((0, 48))

    def Y(self, which: str) -> np.ndarray:
        rows = self.train if which == "train" else self.val
        if not rows:
            return np.zeros((0, len(TARGET_NAMES)), dtype=np.float32)
        return np.array(
            [[float(s.values.get(n, 0.0)) for n in TARGET_NAMES] for s in rows],
            dtype=np.float32,
        )


def split_by_cluster(samples: List[Sample], val_frac: float = 0.2,
                     seed: int = GLOBAL_SEED) -> SplitData:
    clusters: Dict[str, List[Sample]] = {}
    for s in samples:
        clusters.setdefault(s.cluster_key, []).append(s)
    keys = sorted(clusters.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) > 1 else 0
    val_keys = set(keys[:n_val])
    split = SplitData()
    for k in keys:
        (split.val if k in val_keys else split.train).extend(clusters[k])
    return split

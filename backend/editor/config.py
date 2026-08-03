"""Configuration objects for the edit-learning pipeline.

A run is fully described by these dataclasses; they serialise next to every checkpoint, so a
model reloads its own encoder ids, feature layout, architecture and training recipe. Nothing
about a trained editor is implicit.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

_REPO = Path(__file__).resolve().parents[1]
EDITOR_ROOT = Path(os.environ.get("CULLEDIT_EDITOR_DIR", _REPO / "data" / "editor"))
MODELS_DIR = Path(os.environ.get("CULLEDIT_MODELS_DIR", _REPO / "models"))
HF_CACHE = Path(os.environ.get("CULLEDIT_HF_CACHE", MODELS_DIR / "hf"))


# --------------------------------------------------------------------------------------- #
@dataclass
class EncoderConfig:
    """Phase 1 — pretrained vision backbones (HF PyTorch, frozen). Embedding dims are READ
    from each loaded model, never hard-coded, so swapping a variant just works."""
    use_dinov2: bool = True
    use_siglip2: bool = True
    dinov2_id: str = "facebook/dinov2-large"                 # ~1024-d
    siglip2_id: str = "google/siglip2-large-patch16-256"     # ~1024-d (variant decides)
    image_size: int = 224
    freeze: bool = True                                      # frozen backbone (Phase 1 rule)
    batch_size: int = 16
    amp: bool = True

    def enabled(self) -> List[str]:
        out = []
        if self.use_dinov2:
            out.append("dinov2")
        if self.use_siglip2:
            out.append("siglip2")
        return out


@dataclass
class FeatureConfig:
    """Phase 2 — which non-visual feature families to include (all reuse the V4 extractor)."""
    use_metadata: bool = True
    use_handcrafted: bool = True        # histogram/clip/skin/scene/illuminant/etc. (V4 groups)
    hist_bins: int = 12
    include_lens: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModelConfig:
    """Phase 3/5 — regression trunk + per-attribute heads + style latent."""
    trunk_hidden: Tuple[int, ...] = (2048, 1024, 512)
    head_hidden: int = 128
    dropout: float = 0.2
    style_dim: int = 64                 # photographer-style latent width
    style_from: str = "content"         # "content" (mean-pool edits) | "id" (per-catalog embed)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trunk_hidden"] = list(self.trunk_hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d or {})
        if "trunk_hidden" in d and d["trunk_hidden"] is not None:
            d["trunk_hidden"] = tuple(int(x) for x in d["trunk_hidden"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TrainConfig:
    """Phase 4 — optimisation + loss weights."""
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    val_frac: float = 0.15
    seed: int = 1234
    device: str = "auto"                # auto | cuda | mps | cpu
    amp: bool = True
    num_workers: int = 0
    # loss weights (Phase 4). Primary = smoothl1 + huber; the rest are optional regularisers,
    # default-off until MEASURED to help (project law: nothing trusted unmeasured).
    w_smoothl1: float = 1.0
    w_huber: float = 0.5
    w_histogram: float = 0.0
    w_perceptual: float = 0.0
    huber_delta: float = 1.0
    tensorboard: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class EditorConfig:
    """Top-level bundle carried in every checkpoint."""
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # White balance is owned by WB V4 (project rule "do not break White Balance"). The editor
    # still learns temp/tint heads for style, but inference defers WB output to this source.
    wb_source: str = "v4"               # "v4" (defer to WB V4) | "editor" (use editor heads)

    def to_dict(self) -> dict:
        return {"encoder": asdict(self.encoder), "features": self.features.to_dict(),
                "model": self.model.to_dict(), "train": self.train.to_dict(),
                "wb_source": self.wb_source}

    @classmethod
    def from_dict(cls, d: dict) -> "EditorConfig":
        d = d or {}
        c = cls()
        if d.get("encoder"):
            c.encoder = EncoderConfig(**{k: v for k, v in d["encoder"].items()
                                         if k in EncoderConfig.__dataclass_fields__})
        if d.get("features"):
            c.features = FeatureConfig(**{k: v for k, v in d["features"].items()
                                          if k in FeatureConfig.__dataclass_fields__})
        if d.get("model"):
            c.model = ModelConfig.from_dict(d["model"])
        if d.get("train"):
            c.train = TrainConfig.from_dict(d["train"])
        c.wb_source = d.get("wb_source", "v4")
        return c

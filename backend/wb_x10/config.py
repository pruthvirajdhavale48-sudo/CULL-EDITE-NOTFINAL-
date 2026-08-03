"""wb_x10 configuration (spec §13, §15). Strongly typed dataclasses; a run is fully described
by these and serialised with every checkpoint."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Tuple

_REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("CULLEDIT_MODELS_DIR", _REPO / "models"))
X10_ROOT = Path(os.environ.get("CULLEDIT_WBX10_DIR", _REPO / "data" / "wb_x10"))


@dataclass
class EncoderConfig:
    """Frozen visual backbones (spec §4, §5). Dims read from the model at runtime, not assumed."""
    use_dinov2: bool = True
    use_siglip2: bool = True
    dinov2_id: str = "facebook/dinov2-large"                 # spec §4: DINOv2 Large -> ~1024
    siglip2_id: str = "google/siglip2-so400m-patch14-384"    # spec §5
    freeze: bool = True                                      # spec §4: freeze backbone initially
    image_size: int = 384


@dataclass
class ModelConfig:
    """Transformer fusion + head (spec §8, §9)."""
    camera_embed_dim: int = 64          # spec §3
    token_dim: int = 256                # each modality projected to this before fusion
    n_layers: int = 4                   # spec §8
    n_heads: int = 8                    # spec §8
    ff_mult: int = 4
    dropout: float = 0.1
    head_hidden: int = 256              # spec §9 MLP head
    separate_heads: bool = False        # spec §9: two regression heads (Temp, Tint). A/B before default.


@dataclass
class LossConfig:
    """Spec §10 losses."""
    w_huber: float = 1.0
    w_confidence: float = 0.3           # confidence should track actual error
    w_temp_reg: float = 0.05            # temperature regularisation (don't over-correct)
    w_camera_consistency: float = 0.1   # frames of one camera in one window stay consistent
    huber_delta: float = 1.0


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    val_frac: float = 0.15
    seed: int = 1234
    device: str = "auto"                # spec §12: cuda | mps | cpu
    amp: bool = True                    # spec §12: mixed precision
    num_workers: int = 0


@dataclass
class X10Config:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # WB target convention (matches V4 / the resolver): temp is a DELTA from as-shot, tint absolute.
    model_version: str = "wb_x10.0.1"
    # Target SPACE the net regresses in:
    #   "kelvin_delta" (default) — z-scored (temp_delta, tint) in Kelvin. Matches V4.
    #   "mired"        — z-scored mired(absolute_temp) + z-scored tint (spec F1). Perceptually
    #                    uniform, so the loss stops under-fitting warm/cool extremes (the collapse).
    target_space: str = "kelvin_delta"

    def to_dict(self) -> dict:
        return {"encoder": asdict(self.encoder), "model": asdict(self.model),
                "loss": asdict(self.loss), "train": asdict(self.train),
                "model_version": self.model_version, "target_space": self.target_space}

    @classmethod
    def from_dict(cls, d: dict) -> "X10Config":
        d = d or {}
        c = cls()
        for k, klass in (("encoder", EncoderConfig), ("model", ModelConfig),
                         ("loss", LossConfig), ("train", TrainConfig)):
            if d.get(k):
                setattr(c, k, klass(**{kk: vv for kk, vv in d[k].items()
                                       if kk in klass.__dataclass_fields__}))
        c.model_version = d.get("model_version", c.model_version)
        c.target_space = d.get("target_space", c.target_space)
        return c

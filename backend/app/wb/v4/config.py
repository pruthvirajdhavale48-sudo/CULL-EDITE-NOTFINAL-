"""V4 white-balance system — configuration objects.

The V4 pipeline predicts Lightroom-style **Temperature** and **Tint** from RAW-derived
image features plus camera metadata, using a small PyTorch MLP (or, for a controlled A/B,
the legacy Ridge). It lives ALONGSIDE the shipping V2 pipeline and never touches it.

Everything here is a plain dataclass so a run is fully described by two values — a
`FeatureConfig` (what goes into the vector) and a `TrainConfig` (how the model is fit) —
which are serialised next to every checkpoint. Reproducing a model means reloading these
two objects; nothing about a trained model is implicit.

Design rule inherited from the project: the WB target is `temp_delta = photographer_temp -
as_shot_temp` (anchor-relative), while `tint_delta` is kept ABSOLUTE (anchor 0) because the
RAW-derived tint anchor measured as four times noisier than the signal. See
`app/training/admin_train.py` for the measurement this convention rests on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

# Where V4 writes checkpoints, logs and plots. Kept out of the app data dir on purpose:
# these are experiment artifacts, not something a user's install should ever ship.
V4_ROOT = Path(__file__).resolve().parents[3] / "data" / "wb_v4"


# --------------------------------------------------------------------------------------- #
# Feature groups — each can be enabled/disabled independently (Task 6, future-proofing).
# The extractor reads THIS object and nothing else to decide what to compute, so turning a
# group off removes its columns entirely (it never silently zero-fills a disabled group).
# --------------------------------------------------------------------------------------- #
@dataclass
class FeatureGroups:
    use_metadata: bool = True          # camera/lens one-hot + shooting scalars
    use_histograms: bool = True        # RGB/HSV/LAB histograms + moments + clipping + colorfulness
    use_illuminant: bool = True        # gray-world / white-patch / shades-of-gray / max-RGB
    use_faces: bool = True             # mean skin colour/brightness/saturation (if a face is found)
    use_neutral_detector: bool = True  # auto-detected neutral-region colour + confidence
    use_scene_brightness: bool = True  # global / face / background luminance

    def enabled(self) -> list[str]:
        return [k for k, v in asdict(self).items() if v]


@dataclass
class FeatureConfig:
    """What the feature vector contains. `groups` toggles whole families; the scalars below
    tune a family's internal size."""
    groups: FeatureGroups = field(default_factory=FeatureGroups)
    hist_bins: int = 12                # bins per channel for each of RGB/HSV/LAB
    include_lens: bool = False         # lens one-hot. MEASURED off for V2 (hurt temp); default off.
    preview_px: int = 512              # decode size the features are computed at
    face_score: float = 0.6           # YuNet confidence threshold for the face group

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        d = dict(d or {})
        g = d.pop("groups", None)
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if g is not None:
            cfg.groups = FeatureGroups(**{k: v for k, v in g.items()
                                          if k in FeatureGroups.__dataclass_fields__})
        return cfg


# --------------------------------------------------------------------------------------- #
# Training configuration. Defaults are exactly the spec: MLP 512->256->128->2, Huber loss,
# AdamW(lr=1e-3, wd=1e-4), early stopping patience 15, dropout 0.2.
# --------------------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    model_type: str = "mlp"            # "mlp" | "ridge"
    # --- MLP architecture (spec) ---
    hidden: tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.2
    # --- optimisation (spec) ---
    lr: float = 1e-3
    weight_decay: float = 1e-4
    huber_delta: float = 1.0
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 15                 # early-stopping: stop after N epochs with no val improvement
    # --- data ---
    val_frac: float = 0.2
    seed: int = 1234
    # --- runtime ---
    device: str = "auto"              # "auto" | "cuda" | "mps" | "cpu"
    amp: bool = True                   # mixed precision (honoured on CUDA; no-op elsewhere)
    num_workers: int = 0
    # --- logging ---
    tensorboard: bool = True           # falls back to CSV-only if tensorboard is not installed
    # --- ridge (only used when model_type == "ridge") ---
    ridge_l2: float = 5.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d or {})
        if "hidden" in d and d["hidden"] is not None:
            d["hidden"] = tuple(int(x) for x in d["hidden"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# Target layout is fixed and shared by every V4 component.
TARGETS: tuple[str, ...] = ("temp_delta", "tint_delta")
TEMP_IDX = 0
TINT_IDX = 1

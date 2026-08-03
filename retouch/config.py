"""Configuration and strength presets for the portrait-retouch engine.

All processing is parameterised by a RetouchConfig. The five user-facing STRENGTH presets map to
concrete parameters; every value is deliberately conservative so the default look is natural and
texture-preserving (never plastic). Everything is overridable via env or a JSON file so the Rust
worker can pass settings without code changes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Optional

# Repo root: retouch/config.py -> one parent up.
REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("CULLEDIT_MODELS_DIR", REPO_ROOT / "models"))


@dataclass
class RetouchParams:
    """Concrete per-effect parameters (0..1 unless noted)."""
    skin_smooth: float = 0.5          # low-frequency evening strength
    texture_preserve: float = 0.75    # high-frequency (pore) retention — higher = more texture
    blemish: float = 0.6              # blemish/spot removal aggressiveness
    dodge_burn: float = 0.4           # frequency-based tone evening (D&B)
    shine: float = 0.35               # specular knockdown
    max_blemish_frac: float = 0.0012  # a blemish is small vs the face; larger blobs are protected


# The five presets required by the spec.
PRESETS: Dict[str, RetouchParams] = {
    "low":          RetouchParams(skin_smooth=0.30, texture_preserve=0.85, blemish=0.40,
                                  dodge_burn=0.20, shine=0.20),
    "medium":       RetouchParams(skin_smooth=0.50, texture_preserve=0.75, blemish=0.60,
                                  dodge_burn=0.40, shine=0.35),
    "high":         RetouchParams(skin_smooth=0.70, texture_preserve=0.62, blemish=0.75,
                                  dodge_burn=0.55, shine=0.50),
    # "natural" = gentle, texture-first (magazine skin that still looks real)
    "natural":      RetouchParams(skin_smooth=0.40, texture_preserve=0.82, blemish=0.55,
                                  dodge_burn=0.30, shine=0.30),
    # "professional" = stronger evening + D&B but high texture retention (editorial)
    "professional": RetouchParams(skin_smooth=0.62, texture_preserve=0.70, blemish=0.72,
                                  dodge_burn=0.60, shine=0.45),
}


@dataclass
class RetouchConfig:
    strength: str = "medium"                      # low|medium|high|natural|professional
    device: str = os.environ.get("RETOUCH_DEVICE", "auto")   # auto|cuda|mps|cpu
    output_format: str = "tiff"                   # tiff|jpeg|png
    output_bits: int = 16                         # 16 (tiff/png) or 8 (jpeg/png)
    jpeg_quality: int = 95
    preserve_metadata: bool = True
    batch_size: int = 1
    quality_autoreduce: bool = True               # STEP 7: back off strength until natural
    params: RetouchParams = field(default_factory=RetouchParams)

    def __post_init__(self):
        if self.strength in PRESETS:
            self.params = PRESETS[self.strength]

    @classmethod
    def from_json(cls, path: str) -> "RetouchConfig":
        data = json.loads(Path(path).read_text())
        strength = data.get("strength", "medium")
        cfg = cls(strength=strength)
        for k, v in data.items():
            if hasattr(cfg, k) and k != "params":
                setattr(cfg, k, v)
        for k, v in (data.get("params") or {}).items():
            if hasattr(cfg.params, k):
                setattr(cfg.params, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


# Model weight locations (reused from the existing app install — never re-downloaded).
def bisenet_onnx() -> Optional[Path]:
    p = MODELS_DIR / "seg" / "bisenet_faceparse.onnx"
    return p if p.is_file() else None


def lama_dir() -> Optional[Path]:
    p = MODELS_DIR / "retouch" / "lama" / "big-lama"
    return p if p.is_dir() else None


def insightface_dir() -> Optional[Path]:
    p = MODELS_DIR / "insightface"
    return p if p.is_dir() else None

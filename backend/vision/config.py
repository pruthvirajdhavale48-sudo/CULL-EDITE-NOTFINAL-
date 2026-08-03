"""Vision-module configuration (spec §14: each module independently enable/disable-able).

Precedence: env `X10_<MODULE>=1|0`  >  models/vision.json  >  the default below.
EVERY learned/heavy module defaults OFF so the existing pipeline is untouched until you opt in;
the pure-CV modules (blur, composition) and clustering are cheap and also default off only to
keep behaviour byte-identical, but are safe to turn on freely. Weight-gated modules stay inert
(neutral score) until their files exist under `models/<name>/`, regardless of the flag.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict

_REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("CULLEDIT_MODELS_DIR", _REPO / "models"))
_CONFIG_FILE = MODELS_DIR / "vision.json"


@dataclass
class ModuleFlags:
    # pure-CV (no weights) — safe to enable, cheap
    blur: bool = False              # FFT/gradient/edge blur ensemble
    composition: bool = False       # advanced composition geometry
    clustering: bool = False        # DINOv2 + HDBSCAN/FAISS burst clustering
    # weight-gated (need models/<name>/) — inert until weights present
    openseeface: bool = False       # eye/gaze/blink landmarks
    rtmpose: bool = False           # body pose
    sam2: bool = False              # subject segmentation
    serfiq: bool = False            # face image quality
    faceqnet: bool = False          # face sharpness
    siglip2: bool = False           # scene + wedding-event (weights: download)


@dataclass
class VisionConfig:
    flags: ModuleFlags = field(default_factory=ModuleFlags)
    device: str = "auto"            # auto|cuda|mps|cpu (spec §13)
    fp16: bool = True               # honoured on CUDA only (see device.use_fp16)
    batch_size: int = 16            # batch inference (spec §13)
    # SigLIP2 model id (spec §10 — the so400m variant)
    siglip2_id: str = "google/siglip2-so400m-patch14-384"

    def enabled(self, name: str) -> bool:
        """Is a module ON? env override > file > dataclass default."""
        env = os.environ.get(f"X10_{name.upper()}")
        if env is not None:
            return env.strip().lower() in ("1", "true", "on", "yes")
        return bool(getattr(self.flags, name, False))

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


_CONFIG: VisionConfig | None = None


def _load_overrides() -> Dict:
    try:
        if _CONFIG_FILE.is_file():
            return json.loads(_CONFIG_FILE.read_text())
    except Exception:                                    # noqa: BLE001
        pass
    return {}


def get_config() -> VisionConfig:
    """Process-wide config (env > models/vision.json > defaults)."""
    global _CONFIG
    if _CONFIG is None:
        cfg = VisionConfig()
        ov = _load_overrides()
        if "flags" in ov and isinstance(ov["flags"], dict):
            for k, v in ov["flags"].items():
                if hasattr(cfg.flags, k):
                    setattr(cfg.flags, k, bool(v))
        for k in ("device", "fp16", "batch_size", "siglip2_id"):
            if k in ov:
                setattr(cfg, k, ov[k])
        _CONFIG = cfg
    return _CONFIG


def weights_dir(name: str) -> Path:
    """models/<name>/ — where a module's weights live (spec folder structure)."""
    return MODELS_DIR / name

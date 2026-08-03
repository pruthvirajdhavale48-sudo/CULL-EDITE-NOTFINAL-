"""Hair-matting settings and model resolution (STEP 3, 12).

Settings are env-overridable and also read from models/retouch/retouch.json ("hair_matting" block),
matching how the rest of the retouch subsystem is configured. The pretrained P3M weights are reused
from wherever they already live (models/hair_matting OR models/retouch/p3m) — never downloaded twice.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# backend/app/ai/hair_matting/config.py -> repo root is four parents up from this file's app/ dir.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODELS = Path(os.environ.get("CULLEDIT_MODELS_DIR", _REPO_ROOT / "models"))

# Official model (STEP 3). We do not host a mirror; if absent, predict.py guides to the source.
OFFICIAL = {
    "hf_repo": "yishmael/P3M-Net_ViTAE-S_trained_on_P3M-10k",
    "file": "p3m_vitae_ts.pt",
    "license": "https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf",
    "repo": "https://github.com/JizhiziLi/P3M",
    "sha256": None,   # upstream publishes no stable checksum; verified by successful load instead
}

# Candidate weight files, in priority order: a model YOU trained wins over the stock pretrained.
_WEIGHT_CANDIDATES = ("p3m_trained_ts.pt", "p3m_vitae_ts.pt")
# Directories searched for those files (the requested location first, then the existing one).
_SEARCH_DIRS = ("hair_matting", "retouch/p3m")

# Quality presets (STEP 12): the working long-edge the matte is computed at. Higher = finer hair,
# slower. The alpha is edge-refined back up to the source resolution afterwards.
QUALITY_PRESETS: Dict[str, int] = {"fast": 768, "balanced": 1280, "best": 2048}


def _envf(name, default):
    v = os.environ.get(name)
    return v if v is not None else default


@dataclass
class HairMattingSettings:
    enabled: bool = _envf("CULLEDIT_HAIR_MATTING", "1") not in ("0", "", "false")
    quality: str = _envf("CULLEDIT_HAIR_QUALITY", "balanced")     # fast | balanced | best
    use_gpu: bool = _envf("CULLEDIT_HAIR_USE_GPU", "1") not in ("0", "", "false")
    tile_size: int = int(_envf("CULLEDIT_HAIR_TILE", "2048"))     # tile when a side exceeds this
    confidence_threshold: float = float(_envf("CULLEDIT_HAIR_CONF", "0.5"))
    refine_edges: bool = True                                     # guided-filter upsample of alpha
    model_path: Optional[str] = None                             # explicit override

    @property
    def working_edge(self) -> int:
        return QUALITY_PRESETS.get(self.quality, QUALITY_PRESETS["balanced"])

    def resolve_model(self) -> Optional[Path]:
        """First existing weight file across the search dirs (never triggers a download)."""
        if self.model_path:
            p = Path(self.model_path)
            return p if p.is_file() else None
        for d in _SEARCH_DIRS:
            for fn in _WEIGHT_CANDIDATES:
                p = _MODELS / d / fn
                if p.is_file():
                    return p
        return None

    def model_kind(self, path: Optional[Path]) -> str:
        return "trained" if path and path.name == "p3m_trained_ts.pt" else "pretrained"

    def install_dir(self) -> Path:
        return _MODELS / _SEARCH_DIRS[0]      # models/hair_matting (the requested location)


def load_settings() -> HairMattingSettings:
    """Defaults, overlaid by models/retouch/retouch.json -> {"hair_matting": {...}} if present."""
    s = HairMattingSettings()
    cfg = _MODELS / "retouch" / "retouch.json"
    try:
        if cfg.is_file():
            import json
            data = json.loads(cfg.read_text()).get("hair_matting") or {}
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, v)
    except Exception:  # noqa: BLE001
        pass
    return s


# A dict view for status/API responses (STEP 12/13).
def settings_dict(s: HairMattingSettings) -> Dict:
    return {"enabled": s.enabled, "quality": s.quality, "use_gpu": s.use_gpu,
            "tile_size": s.tile_size, "confidence_threshold": s.confidence_threshold,
            "working_edge": s.working_edge}


CANDIDATE_NAMES: List[str] = list(_WEIGHT_CANDIDATES)

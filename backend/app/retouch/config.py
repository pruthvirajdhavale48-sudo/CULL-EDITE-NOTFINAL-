"""Retouch subsystem configuration — the SINGLE source of truth.

Nothing about the models is hardcoded in the pipeline: every path, source, threshold and
slider default lives here and is overridable, in priority order, by

    1. a JSON file  (env CULLEDIT_RETOUCH_CONFIG, else <repo>/models/retouch/retouch.json)
    2. environment variables
    3. the defaults below

so the same code runs whether a model is present, absent, or swapped for a different build —
which is exactly what lets MirrorPPR weights be dropped into models/retouch/mirrorppr/ and be
picked up automatically, with no code change (see adapters.mirrorppr_adapter).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Repo root: backend/app/retouch/config.py -> three parents up.
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Where every retouch model lives. Kept OUT of the shared models/ root (which holds
# insightface / yunet / eye_state) under a `retouch/` namespace, but fully overridable.
MODELS_DIR = Path(os.environ.get(
    "CULLEDIT_RETOUCH_MODELS_DIR",
    os.environ.get("CULLEDIT_MODELS_DIR", _REPO_ROOT / "models"),
)) / "retouch"


@dataclass
class ModelSpec:
    """How to obtain ONE model, and where it lives on disk.

    `source` is either a Hugging Face repo id (kind="hf") or a direct URL (kind="url").
    `sha256` is checked ONLY when provided — most upstreams publish no stable checksum, so a
    missing value means "verify by a successful, non-trivial download" rather than a fake hash.
    `verified` flags whether the default source URL/repo has been confirmed by us; an unverified
    default still works, but the downloader warns and invites an override.
    """
    key: str                      # registry key & sub-folder name (models/retouch/<key>/)
    kind: str                     # "hf" | "url"
    source: str                   # HF repo id, or a direct download URL
    files: List[str] = field(default_factory=list)   # specific files to fetch (hf); [] = whole repo
    sha256: Optional[str] = None  # optional integrity check
    archive: bool = False         # url points at a .zip/.tar to extract
    optional: bool = False        # not required for the pipeline to run
    verified: bool = True         # is the default source confirmed?
    dir_override: Optional[str] = None   # store this model elsewhere (e.g. a drive with room)
    min_weight_bytes: int = 1     # a "present" model must hold a weight file at least this big
    note: str = ""

    @property
    def dir(self) -> Path:
        return Path(self.dir_override) if self.dir_override else (MODELS_DIR / self.key)


# --------------------------------------------------------------------------- #
# Model registry — the ONLY place download sources are named.
#
# HONESTY: FireRed, SAM2, CodeFormer and RealESRGAN sources are known-good. BiSeNet and LaMa
# have no single canonical Hugging Face home, so their defaults are the community weights most
# builds use and are marked verified=False — override them in retouch.json / env if your build
# expects a different file. MirrorPPR has NO downloadable weights (confirmed) so it has no
# source at all: it is enabled only when a user drops weights into its folder by hand.
# --------------------------------------------------------------------------- #
_DEFAULT_REGISTRY: Dict[str, ModelSpec] = {
    "firered": ModelSpec(
        key="firered", kind="hf",
        source="FireRedTeam/FireRed-Image-Edit-1.1",
        note="Production image-edit model — hair cleanup. Auto-downloaded from Hugging Face.",
    ),
    "sam2": ModelSpec(
        key="sam2", kind="hf",
        source="facebook/sam2-hiera-large",
        note="Precise mask generation.",
    ),
    "p3m": ModelSpec(
        key="p3m", kind="hf",
        source="yishmael/P3M-Net_ViTAE-S_trained_on_P3M-10k",
        files=["p3m_vitae_ts.pt"],
        note="Trained portrait hair-matting (P3M-10K). TorchScript — accurate hair silhouette for "
             "flyaway detection where BiSeNet mislabels. Runs on CPU (~3s, MPS-unsupported op).",
    ),
    "bisenet": ModelSpec(
        key="bisenet", kind="url",
        source=os.environ.get(
            "CULLEDIT_BISENET_URL",
            "https://github.com/zllrunning/face-parsing.PyTorch/raw/master/res/cp/79999_iter.pth",
        ),
        files=["79999_iter.pth"], verified=False,
        note="Face parsing (skin/eyes/lips/brows/hair/ears/neck). Confirm/override the URL for "
             "your build.",
    ),
    "lama": ModelSpec(
        key="lama", kind="url",
        source=os.environ.get(
            "CULLEDIT_LAMA_URL",
            "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip",
        ),
        archive=True, verified=False,
        note="Inpainting where pixels were removed. Confirm/override the URL for your build.",
    ),
    "codeformer": ModelSpec(
        key="codeformer", kind="url",
        source="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        files=["codeformer.pth"],
        note="Face restoration — runs only below the quality threshold.",
    ),
    "realesrgan": ModelSpec(
        key="realesrgan", kind="url",
        source="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        files=["RealESRGAN_x4plus.pth"],
        note="Upscale — runs only below the resolution threshold.",
    ),
    # MirrorPPR: interface-only. No source (no verifiable public weights). The adapter reports
    # "MirrorPPR weights not installed" until a user places weights under its folder.
    "mirrorppr": ModelSpec(
        key="mirrorppr", kind="url", source="", optional=True, verified=False,
        note="Skin retouch. No public weights — DISABLED until weights are dropped into "
             "models/retouch/mirrorppr/. Never substituted.",
    ),
}


@dataclass
class RetouchConfig:
    models_dir: Path = MODELS_DIR
    registry: Dict[str, ModelSpec] = field(default_factory=lambda: dict(_DEFAULT_REGISTRY))

    # --- backend ---
    # "auto" picks CUDA -> DirectML -> Metal(MPS) -> CPU. Force with CULLEDIT_RETOUCH_DEVICE.
    device: str = os.environ.get("CULLEDIT_RETOUCH_DEVICE", "auto")
    fp16: bool = os.environ.get("CULLEDIT_RETOUCH_FP16", "1") not in ("0", "", "false")
    offline: bool = os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true")

    # --- gates (a step runs ONLY when its condition holds) ---
    codeformer_quality_threshold: float = 0.55   # run CodeFormer when face quality < this
    realesrgan_min_long_edge: int = 2048         # run RealESRGAN when the long edge < this
    tile_size: int = 512                         # auto-tiling for VRAM; 0 = no tiling

    # --- batching ---
    batch_size: int = int(os.environ.get("CULLEDIT_RETOUCH_BATCH", "4"))
    num_workers: int = int(os.environ.get("CULLEDIT_RETOUCH_WORKERS", "2"))

    # --- sliders (0..100) — user-facing strengths, defaults deliberately conservative so the
    #     out-of-the-box look is natural, never plastic ---
    skin_strength: int = 55
    hair_cleanup: int = 50
    texture_preserve: int = 75
    natural_look: int = 80
    shine_reduction: int = 45

    def spec(self, key: str) -> ModelSpec:
        return self.registry[key]


def _config_path() -> Path:
    return Path(os.environ.get("CULLEDIT_RETOUCH_CONFIG", MODELS_DIR / "retouch.json"))


def load_config() -> RetouchConfig:
    """Defaults, then overlay the JSON file if present. Missing//malformed JSON is ignored so a
    bad edit can never stop the app from loading."""
    cfg = RetouchConfig()
    p = _config_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text())
            # scalar overrides
            for k, v in (data.get("settings") or {}).items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            # per-model source overrides: {"models": {"bisenet": {"source": "...", "sha256": "..."}}}
            for key, ov in (data.get("models") or {}).items():
                if key in cfg.registry:
                    spec = cfg.registry[key]
                    for f in ("source", "kind", "sha256", "archive", "verified", "dir_override"):
                        if f in ov:
                            setattr(spec, f, ov[f])
                    if "dir" in ov:            # alias
                        spec.dir_override = ov["dir"]
                    if "files" in ov:
                        spec.files = list(ov["files"])
    except Exception:
        pass
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    return cfg


# A process-wide singleton so every module reads the same config.
CONFIG = load_config()

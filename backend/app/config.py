"""Central configuration for CullAndEdit.

Single source of truth for:
  - runtime paths & the FastAPI port
  - the Pure Graphite palette tokens (mirrored by the frontend palette file)
  - the global determinism seed
  - the configurable Lightroom XMP mapping (culling flags/ratings/labels)

Nothing here reaches the network. All paths are local.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Determinism — HARD CONSTRAINT: deterministic given same models + inputs.
# --------------------------------------------------------------------------- #
GLOBAL_SEED = 1729


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    """Seed every RNG we might touch. Called at process startup."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# backend/app/config.py  -> repo root is two parents up from this file's dir.
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent

MODELS_DIR = Path(os.environ.get("CULLEDIT_MODELS_DIR", REPO_ROOT / "models"))
DATA_DIR = Path(os.environ.get("CULLEDIT_DATA_DIR", REPO_ROOT / "data"))
JOBS_DIR = Path(os.environ.get("CULLEDIT_JOBS_DIR", DATA_DIR / "jobs"))

for _p in (MODELS_DIR, DATA_DIR, JOBS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
HOST = os.environ.get("CULLEDIT_HOST", "127.0.0.1")
PORT = int(os.environ.get("CULLEDIT_PORT", "8765"))  # NON-NEGOTIABLE: 8765
ALLOW_NETWORK = False  # hard-off; asserted by tests

# External CLI tools (local binaries only).
EXIFTOOL_BIN = os.environ.get("CULLEDIT_EXIFTOOL", "exiftool")
DNG_CONVERTER_BIN = os.environ.get(
    "CULLEDIT_DNG_CONVERTER",
    # Adobe DNG Converter default install locations (headless CLI).
    "/Applications/Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter"
    if os.name != "nt"
    else r"C:\Program Files\Adobe\Adobe DNG Converter\Adobe DNG Converter.exe",
)

# --------------------------------------------------------------------------- #
# Pure Graphite palette — mirrored by frontend/src/theme/palette (do not drift).
# --------------------------------------------------------------------------- #
PALETTE = {
    "bg": "#181818",
    "bg_elevated": "#202020",
    "bg_panel": "#242424",
    "border": "#333333",
    "text": "#ececec",
    "text_muted": "#9a9a9a",
    "gold": "#e6b84a",  # accent
    "gold_dim": "#b8933a",
    "selected": "#3fae6b",  # cull bucket colors
    "extra": "#5a8fd6",
    "rejected": "#c65454",
}
BRAND = "CullAndEdit — PHOTO · CULL · EDIT"


# --------------------------------------------------------------------------- #
# Lighting-session clustering thresholds (Module 1)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ClusterConfig:
    time_gap_seconds: float = 240.0  # >4 min gap starts a new session candidate
    hist_distance_threshold: float = 0.32  # color-histogram chi-square split
    iso_jump_stops: float = 2.0  # large ISO jumps hint a lighting change
    min_cluster_size: int = 1


# --------------------------------------------------------------------------- #
# Culling → Lightroom XMP mapping (Module 2 / 6). Fully configurable.
# Lightroom reads: xmp:Rating (0-5), xmp:Label (color string), pick flag lives in
# the crs namespace only for LrC-native flags — we expose rating + label + a
# custom marker so the mapping is user-tunable without code changes.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CullMapping:
    # bucket -> (rating, color_label, lightroom_pick_flag)
    #   pick flag: 1 = flagged/pick, 0 = unflagged, -1 = rejected
    #   stars: Selected 5, Extra 4, Rejected 1 (the photographer's chosen scheme). The colour
    #   is only the DEFAULT — the job screen's Color Labels picker overrides it per bucket.
    selected: tuple = (5, "Green", 1)
    extra: tuple = (4, "Yellow", 0)
    rejected: tuple = (1, "Red", -1)

    def for_bucket(self, bucket: str) -> tuple:
        return {
            "Selected": self.selected,
            "Extra": self.extra,
            "Rejected": self.rejected,
        }[bucket]


# --------------------------------------------------------------------------- #
# WB resolver clamps (Module 4)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WBConfig:
    max_temp_delta_k: float = 900.0  # clamp per-frame temp correction (Kelvin)
    # Per-frame tint correction cap. Raised 12 -> 50 (2026-07-19) at the photographer's
    # request ("don't set a limit on tint") so a per-photo tint is never clipped below their
    # real range (-20..+43). 50 leaves a sanity bound against an outlier cast; the AI's own
    # tint delta is small anyway (~1.5 measured) so this mainly frees the measured-neutral
    # and manual-slider tint to pass through per photo.
    max_tint_delta: float = 50.0
    layer3_max_temp_delta_k: float = 500.0  # Layer-3 pixel refinement clamp
    layer3_max_tint_delta: float = 8.0
    # Weight of cluster-median smoothing — keeps WB consistent across frames of the
    # SAME lighting session. Safe to keep high now that the anchor is a per-cluster
    # median of the camera's MEASURED temp: sessions differ from each other (warm
    # marquee vs daylight), so this no longer collapses the whole shoot onto one WB.
    cluster_median_blend: float = 0.6
    # Scene-prior soft-clamp (app/wb/wb_scene_priors.py): per-frame, classifies the lighting
    # scene from EXIF and pulls an out-of-band model prediction into that scene's plausible
    # Kelvin/tint band BEFORE cluster-median aggregation. Inference-time only — model,
    # training and heteroscedastic heads are untouched. Off => byte-identical to prior output.
    scene_priors_enabled: bool = True
    # The scene prior clamps TEMPERATURE by default (its purpose: fix outdoor-too-blue /
    # indoor-too-warm drift). Tint clamping is OFF by default: the photographer's real
    # per-photo tint spans a far wider range (measured std 7, -3..29) than any single
    # scene band, so clamping tint to a narrow band re-pins it ("tint stuck at 15").
    scene_prior_clamp_tint: bool = False


@dataclass(frozen=True)
class Settings:
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    cull_mapping: CullMapping = field(default_factory=CullMapping)
    wb: WBConfig = field(default_factory=WBConfig)
    delivery_cap: int | None = None  # exact-count cap constrains Selected only


SETTINGS = Settings()

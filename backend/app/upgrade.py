"""Optional-module registry for the AI-editing upgrade (spec points 8 & 11).

Every new upgrade component is OPTIONAL and controlled by one flag here, so existing projects keep
working with no retraining and every heavy model can be turned off on a memory-constrained machine.
A component is ACTIVE only when (a) its flag is on AND (b) its weights resolve on disk; otherwise the
pipeline uses the documented fallback. Nothing here changes DB schemas, public APIs, or the heads.

Config precedence: env var  >  models/upgrade.json  >  the default below.
Defaults are deliberately CONSERVATIVE: the speculative/heavy backbones default OFF (they must beat
the WB/develop benchmark before being trusted — DINOv2/SigLIP2 are already installed-but-idle for
exactly this reason). The safe evaluators/segmentation default to "on if weights present".
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("cullandedit.upgrade")

_REPO = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("CULLEDIT_MODELS_DIR", _REPO / "models"))


@dataclass
class Module:
    key: str
    default_on: bool                 # default enable state (weights still gate actual use)
    weights: str                     # relative path under models/ (a file or dir)
    fallback: str                    # what happens when unavailable
    note: str
    heavy: bool = False              # True => needs GPU / big RAM; keep OFF on the 16 GB Mac

    @property
    def path(self) -> Path:
        return MODELS / self.weights

    def present(self) -> bool:
        p = self.path
        return p.exists() and (p.is_file() or any(p.iterdir()) if p.is_dir() else True)


# The single source of truth for every optional upgrade component.
REGISTRY: Dict[str, Module] = {
    # --- feature backbones (point 2) — heavy, default OFF, must beat the benchmark first ---
    "dinov2_primary": Module("dinov2_primary", False, "encoders/dinov2_vitl14.onnx",
                             "existing features_from_array() classical vector",
                             "DINOv2-L primary visual backbone.", heavy=True),
    "siglip2":        Module("siglip2", False, "encoders/siglip2_so400m.onnx",
                             "skip semantic embedding", "SigLIP2 scene/semantic embedding.", heavy=True),
    "eva_clip":       Module("eva_clip", False, "encoders/eva_clip.onnx",
                             "skip aesthetic embedding", "EVA-CLIP aesthetic/colour embedding.", heavy=True),
    "internvit":      Module("internvit", False, "encoders/internvit.onnx",
                             "skip scene embedding", "InternViT event/scene embedding.", heavy=True),
    "feature_fusion": Module("feature_fusion", False, "encoders/fusion.pt",
                             "use the single active backbone as-is",
                             "Attentive fusion of the enabled embeddings.", heavy=True),
    # --- quality evaluators (point 3) — SAFE: score outputs, never predict sliders ---
    "quality_eval":   Module("quality_eval", True, "quality",
                             "classical exposure/blur/clip/saturation metrics only",
                             "MANIQA/MUSIQ/NIMA as edit-quality GATES (optional; classical fallback).",),
    # NIMA+MUSIQ+MANIQA run together (app/quality/ensemble.py). On-if-weights; classical floor
    # always. Consumers (culling rank, edit gate) opt in per task + measure — never forced into WB.
    "iqa_ensemble":   Module("iqa_ensemble", True, "quality",
                             "classical sharpness/exposure quality score only",
                             "NIMA+MUSIQ+MANIQA simultaneous quality/aesthetic ensemble.",),
    # AIMv2 encoder — feature source only, idle until a head consumes it (like DINOv2).
    "aimv2":          Module("aimv2", False, "encoders/aimv2.onnx",
                             "no AIMv2 features (NIMA/MUSIQ/MANIQA still score)",
                             "AIMv2 (Apple) vision encoder for a future aesthetic head.", heavy=True),
    # CURL global enhancement, trained on MIT-Adobe FiveK — optional editing module, default OFF.
    "curl_enhance":   Module("curl_enhance", False, "enhance/curl.onnx",
                             "no CURL enhancement (existing develop pipeline untouched)",
                             "CURL neural curve-layer global tone/colour enhancement (FiveK-trained).", heavy=True),
    # --- creative colour + local enhancement (points 4,5) — heavy, default OFF ---
    "ia_3dlut":       Module("ia_3dlut", False, "grade/ia_3dlut.pt",
                             "no creative LUT (tonal/WB sliders untouched either way)",
                             "IA-3DLUT creative colour grade ONLY (never touches exposure/WB/tone).", heavy=True),
    "hdrnet":         Module("hdrnet", False, "local/hdrnet.pt",
                             "no local enhancement (DeepLPF is the alt)",
                             "HDRNet local edits (faces/sky/dress/bg/windows/shadows).", heavy=True),
    "deeplpf":        Module("deeplpf", False, "local/deeplpf.pt",
                             "no local enhancement", "DeepLPF — alternative to HDRNet.", heavy=True),
    # --- segmentation for local edits (point 7) — additive masks, don't change the heads ---
    "segformer_sky":  Module("segformer_sky", True, "seg/segformer_sky.onnx",
                             "no sky mask (sky edits skipped)", "SegFormer sky segmentation.",),
    "bisenet_face":   Module("bisenet_face", True, "seg/bisenet_faceparse.onnx",
                             "heuristic YCrCb skin mask", "BiSeNet face parsing (already used).",),
    "vitmatte_hair":  Module("vitmatte_hair", True, "seg/vitmatte.onnx",
                             "P3M / MODNet matte (already present)", "ViTMatte high-quality hair matte.", heavy=True),
    "u2net_saliency": Module("u2net_saliency", True, "seg/u2net.onnx",
                             "OpenCV saliency (already used for crop)", "U²-Net saliency / crop suggestion.",),
    "depth_anything": Module("depth_anything", False, "seg/depth_anything_v2.onnx",
                             "no depth-aware local editing", "Depth Anything V2 for depth-aware local edits.", heavy=True),
    "lsd_straighten": Module("lsd_straighten", True, "",   # no weights — pure OpenCV, already shipped
                             "already the active straightening path", "OpenCV LSD horizon/architectural straighten.",),
}


def _overrides() -> dict:
    out = {}
    cfg = MODELS / "upgrade.json"
    try:
        if cfg.is_file():
            out = json.loads(cfg.read_text())
    except Exception:  # noqa: BLE001
        pass
    return out


def enabled(key: str) -> bool:
    """A module is enabled when its flag is on (env > json > default). Enablement does NOT imply the
    weights exist — call active() for the real 'will it run' answer."""
    m = REGISTRY.get(key)
    if m is None:
        return False
    env = os.environ.get(f"CULLEDIT_UP_{key.upper()}")
    if env is not None:
        return env not in ("0", "", "false")
    ov = _overrides().get(key)
    if isinstance(ov, bool):
        return ov
    if isinstance(ov, dict) and "enabled" in ov:
        return bool(ov["enabled"])
    return m.default_on


def active(key: str) -> bool:
    """True only if enabled AND the weights are present (this is what call-sites gate on)."""
    m = REGISTRY.get(key)
    return bool(m and enabled(key) and (m.weights == "" or m.present()))


def status() -> List[dict]:
    """Full report for docs / an admin panel (spec point 11)."""
    rows = []
    for k, m in REGISTRY.items():
        rows.append({"key": k, "enabled": enabled(k), "weights_present": m.weights == "" or m.present(),
                     "active": active(k), "heavy": m.heavy, "weights": str(m.path) if m.weights else "(none)",
                     "fallback": m.fallback, "note": m.note})
    return rows

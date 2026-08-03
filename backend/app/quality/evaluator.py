"""Quality evaluator — scores an edited image and flags technical defects (spec point 3).

Classical metrics run always (cheap, deterministic, offline). Learned IQA models (NIMA aesthetic,
MUSIQ/MANIQA technical) are OPTIONAL — used only when their weights are installed and their upgrade
flag is on; otherwise the classical verdict stands. This module never predicts an edit; it only
judges one, so a caller can reject/refine an over- or under-exposed, blurry, clipped or over-
saturated prediction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("cullandedit.quality")


@dataclass
class QualityReport:
    verdict: str                              # "ok" | "refine" | "reject"
    issues: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    scores: Dict[str, float] = field(default_factory=dict)   # learned IQA, when available

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "issues": self.issues,
                "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
                "scores": {k: round(v, 4) for k, v in self.scores.items()}}


# thresholds — deliberately lenient so it only fires on genuinely bad output (env-tunable).
import os as _os
_HL_CLIP = float(_os.environ.get("CULLEDIT_Q_HL_CLIP", "0.12"))     # >12% blown highlights => over
_SH_CLIP = float(_os.environ.get("CULLEDIT_Q_SH_CLIP", "0.18"))     # >18% crushed shadows => under
_BLUR_MIN = float(_os.environ.get("CULLEDIT_Q_BLUR", "35.0"))       # var-of-Laplacian floor
_OVERSAT = float(_os.environ.get("CULLEDIT_Q_OVERSAT", "0.25"))     # >25% near-max saturation


def _classical(rgb: np.ndarray) -> QualityReport:
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    n = g.size
    hl = float((g >= 250).sum()) / n                       # blown highlights
    sh = float((g <= 5).sum()) / n                         # crushed shadows
    mean_luma = float(g.mean()) / 255.0
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())       # focus proxy
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    oversat = float((hsv[..., 1] >= 250).sum()) / n
    # per-channel hard clipping (a colour cast blown in one channel)
    clip = max(float((rgb[..., c] >= 254).mean()) for c in range(3))

    issues: List[str] = []
    if hl > _HL_CLIP:
        issues.append(f"overexposed (highlights clipped {hl:.0%})")
    if sh > _SH_CLIP:
        issues.append(f"underexposed (shadows crushed {sh:.0%})")
    if blur < _BLUR_MIN:
        issues.append(f"soft/blurry (focus {blur:.0f})")
    if oversat > _OVERSAT:
        issues.append(f"over-saturated ({oversat:.0%} near-max)")
    if clip > 0.20:
        issues.append(f"channel clipping ({clip:.0%})")

    # verdict: hard defects (exposure/clipping) reject; softness/saturation refine.
    hard = any("exposed" in i or "clipping" in i for i in issues)
    verdict = "reject" if hard else ("refine" if issues else "ok")
    return QualityReport(verdict=verdict, issues=issues,
                         metrics={"highlights_clip": hl, "shadows_clip": sh, "mean_luma": mean_luma,
                                  "focus": blur, "oversaturation": oversat, "channel_clip": clip})


def _learned_scores(rgb: np.ndarray) -> Dict[str, float]:
    """NIMA/MUSIQ/MANIQA scores via the quality ENSEMBLE (correct per-model pre/post-processing),
    when installed+enabled — else {}. Fully optional; the classical verdict stands without it."""
    try:
        from .. import upgrade
        if not upgrade.active("quality_eval"):
            return {}
        from .ensemble import score_image
        s = score_image(rgb)
        scores = dict(s.per_model)                    # nima (1-10), musiq/maniqa (0-1)
        scores["ensemble_overall"] = s.overall        # fused [0,1]
        if s.technical is not None:
            scores["ensemble_technical"] = s.technical
        return scores
    except Exception:  # noqa: BLE001
        return {}


def evaluate(rgb: np.ndarray) -> QualityReport:
    """Score an edited RGB uint8 image. Classical always; learned IQA when available."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return QualityReport(verdict="ok", issues=["not an RGB image — skipped"])
    report = _classical(rgb[..., :3])
    report.scores = _learned_scores(rgb[..., :3])
    # A strong learned aesthetic/technical score can DOWNGRADE a soft "refine" to "ok"; it never
    # upgrades a hard exposure/clip reject (a physically clipped file is clipped regardless).
    if report.verdict == "refine" and report.scores:
        nima = report.scores.get("nima")
        if nima is not None and nima >= 5.5:
            report.verdict = "ok"
    return report

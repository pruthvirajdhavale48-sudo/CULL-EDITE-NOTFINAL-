"""Fused scoring engine (spec §12).

Takes the EXISTING culling score (unchanged, always present) plus whatever new vision signals are
available and produces one `overall_score` in [0,100]. It is:

  - ADDITIVE: with no new signals it returns the existing score scaled to 0-100, so behaviour is
    identical to today. Each new signal only refines the number when its module is enabled AND
    produced a value.
  - RENORMALISING: weights are applied only over the signals actually present, so a missing
    module never drags the score down — it simply doesn't vote.
  - TRANSPARENT: `fuse()` returns the per-signal contributions for debugging/telemetry.

Signals (each optional, [0,1] unless noted):
    existing_score      the current pipeline's quality/aesthetic score (REQUIRED, the anchor)
    eye_open            OpenSeeFace mean eye-openness (§1)   |  blink -> 1-blink here
    pose_score          RTMPose (§2)
    subject_score       SAM2 subject coverage/occlusion (§3)
    face_quality        SER-FIQ ⊕ FaceQNet (§4,§5)
    blur_score          FFT blur ensemble (§8)
    composition_score   advanced composition (§9)
    scene_confidence    SigLIP2 scene top-1 (§10)
    event_confidence    SigLIP2 wedding-event top-1 (§11)
    aesthetic_score     optional learned aesthetic (e.g. NIMA) if present
    technical_quality   optional learned technical IQA (e.g. MUSIQ/MANIQA) if present
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

# Default relative weights. The anchor (existing pipeline) keeps the majority vote so the new
# signals REFINE rather than REPLACE it — matching the project's "don't rewrite the pipeline" rule.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "existing_score": 0.40,
    "blur_score": 0.12,
    "face_quality": 0.10,
    "eye_open": 0.08,
    "composition_score": 0.08,
    "pose_score": 0.06,
    "subject_score": 0.05,
    "aesthetic_score": 0.05,
    "technical_quality": 0.04,
    "scene_confidence": 0.01,
    "event_confidence": 0.01,
}


@dataclass
class SignalBundle:
    existing_score: float                  # REQUIRED anchor, [0,1]
    eye_open: Optional[float] = None
    pose_score: Optional[float] = None
    subject_score: Optional[float] = None
    face_quality: Optional[float] = None
    blur_score: Optional[float] = None
    composition_score: Optional[float] = None
    scene_confidence: Optional[float] = None
    event_confidence: Optional[float] = None
    aesthetic_score: Optional[float] = None
    technical_quality: Optional[float] = None

    def present(self) -> Dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items() if v is not None}


@dataclass
class ScoreResult:
    overall_score: float                   # 0-100
    contributions: Dict[str, float] = field(default_factory=dict)   # weighted, pre-scale
    used_signals: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"overall_score": round(self.overall_score, 2),
                "used_signals": self.used_signals,
                "contributions": {k: round(v, 4) for k, v in self.contributions.items()}}


# DYNAMIC SCENE WEIGHTS (spec §6) — the same signal matters differently per scene. A portrait
# lives or dies on eyes/face; a reception is about the moment (blur/pose matter less); a detail
# shot is all sharpness/composition. These are multiplicative nudges on the base weights; a scene
# not listed uses the base weights unchanged.
SCENE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "portrait":   {"eye_open": 2.0, "face_quality": 1.8, "blur_score": 1.3, "composition_score": 1.2},
    "couple":     {"eye_open": 1.8, "face_quality": 1.6, "composition_score": 1.3, "pose_score": 1.2},
    "group":      {"eye_open": 2.2, "face_quality": 1.3, "pose_score": 1.2},
    "reception":  {"eye_open": 1.3, "blur_score": 0.7, "pose_score": 0.7, "event_confidence": 1.5},
    "dance":      {"blur_score": 0.5, "pose_score": 1.4, "event_confidence": 1.5},
    "detail":     {"blur_score": 1.8, "composition_score": 1.6, "eye_open": 0.0, "face_quality": 0.0},
    "decor":      {"composition_score": 1.6, "blur_score": 1.4, "eye_open": 0.0, "face_quality": 0.0},
}


class ScoreEngine:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = dict(weights or DEFAULT_WEIGHTS)

    def fuse(self, bundle: SignalBundle, scene: Optional[str] = None,
             confidences: Optional[Dict[str, float]] = None) -> ScoreResult:
        """Fuse to overall_score (0-100).

        `scene`       — spec §6 dynamic weights: multiply per-signal weights by the scene profile.
        `confidences` — spec §7 confidence scoring: {signal: [0,1]} scales that signal's WEIGHT by
                        its confidence, so a low-confidence model votes proportionally less.
        Signals are already normalised to [0,1] by their modules (spec §5); weights renormalise
        over whatever is present, so a missing/zero-weighted signal simply doesn't vote.
        """
        present = bundle.present()
        scene_mul = SCENE_WEIGHTS.get((scene or "").lower(), {})
        conf = confidences or {}
        w: Dict[str, float] = {}
        for k in present:
            base = self.weights.get(k, 0.0) * scene_mul.get(k, 1.0)
            base *= float(max(0.0, min(1.0, conf.get(k, 1.0))))
            w[k] = base
        wsum = sum(w.values())
        if wsum <= 0:                                     # nothing weighted -> anchor only
            val = present.get("existing_score", 0.5)
            return ScoreResult(val * 100.0, {"existing_score": val}, list(present))
        contrib = {k: (w[k] / wsum) * present[k] for k in present}
        overall = sum(contrib.values())
        return ScoreResult(float(max(0.0, min(1.0, overall)) * 100.0), contrib,
                           sorted(present.keys()))


def fuse_score(existing_score: float, scene: Optional[str] = None,
               confidences: Optional[Dict[str, float]] = None, **signals) -> ScoreResult:
    """Convenience: fuse the existing score with any keyword signals (None ones are ignored),
    optionally scene-weighted (§6) and confidence-scaled (§7)."""
    bundle = SignalBundle(existing_score=existing_score,
                          **{k: v for k, v in signals.items()
                             if k in SignalBundle.__dataclass_fields__ and v is not None})
    return ScoreEngine().fuse(bundle, scene=scene, confidences=confidences)

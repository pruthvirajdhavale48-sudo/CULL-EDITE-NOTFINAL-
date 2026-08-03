"""Quality ENSEMBLE — every available assessor, run simultaneously, fused into one score.

This is the "all models work together" layer. Given one RGB image it runs NIMA, MUSIQ and
MANIQA concurrently (independent ONNX sessions, so a thread pool overlaps their latency),
optionally pulls an AIMv2 embedding, and fuses the results into a single `EnsembleScore`:

  - aesthetic  in [1,10]  (NIMA; the "would a human like this" axis)
  - technical  in [0,1]   (mean of MUSIQ + MANIQA; the "is it sharp / clean" axis)
  - overall    in [0,1]   (a weighted blend of the two, for a single ranking number)

A classical sharpness/exposure score is ALWAYS computed, so the ensemble returns a usable
number even with zero learned models installed (graceful degradation — the whole project's
rule). Which members actually fired is reported in `.active`, so a caller/UI never implies a
score came from a model that wasn't there.

The ensemble is a JUDGE, not an editor. Its natural consumers are culling (rank keepers by
quality) and the edit quality-gate. It is deliberately NOT wired into white balance or tone:
those are physical targets where semantic/aesthetic models were measured to HURT (see the
DINOv2 WB finding). Enabling it for a task is gated + measured, never assumed.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import iqa


# Fusion weights (env-tunable). aesthetic is rescaled 1..10 -> 0..1 before blending.
_W_AESTHETIC = float(os.environ.get("CULLEDIT_IQA_W_AESTHETIC", "0.5"))
_W_TECHNICAL = float(os.environ.get("CULLEDIT_IQA_W_TECHNICAL", "0.5"))


@dataclass
class EnsembleScore:
    overall: float                                   # [0,1] single ranking number
    aesthetic: Optional[float] = None                # [1,10] NIMA
    technical: Optional[float] = None                # [0,1] MUSIQ+MANIQA
    per_model: Dict[str, float] = field(default_factory=dict)
    active: List[str] = field(default_factory=list)  # which learned members fired
    classical: float = 0.0                           # always-present fallback [0,1]
    embedding: Optional[np.ndarray] = None           # AIMv2 features, when requested/available

    def as_dict(self) -> dict:
        return {"overall": round(self.overall, 4),
                "aesthetic": None if self.aesthetic is None else round(self.aesthetic, 3),
                "technical": None if self.technical is None else round(self.technical, 4),
                "per_model": {k: round(v, 4) for k, v in self.per_model.items()},
                "active": self.active, "classical": round(self.classical, 4)}


def _classical_quality(rgb: np.ndarray) -> float:
    """Cheap, always-available technical score in [0,1]: sharpness gated by exposure sanity.
    Not a replacement for the learned models — a floor so the ensemble never returns nothing."""
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    sharp_n = 1.0 - np.exp(-sharp / 300.0)               # saturating: ~0 blurry, ->1 crisp
    lum = g.astype(np.float32) / 255.0
    exposure_ok = 1.0 - min(1.0, float((lum > 0.98).mean() + (lum < 0.02).mean()) * 3.0)
    return float(np.clip(0.7 * sharp_n + 0.3 * exposure_ok, 0.0, 1.0))


class QualityEnsemble:
    """Runs every installed assessor together. Reuses one thread pool across calls so a batch
    (culling a shoot) doesn't pay pool-spawn cost per image."""

    def __init__(self, max_workers: int = 3):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def score(self, rgb: np.ndarray, want_embedding: bool = False) -> EnsembleScore:
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        rgb = rgb[..., :3]

        # Launch the learned members concurrently.
        futs = {"nima": self._pool.submit(iqa.nima_score, rgb),
                "musiq": self._pool.submit(iqa.musiq_score, rgb),
                "maniqa": self._pool.submit(iqa.maniqa_score, rgb)}
        emb_fut = self._pool.submit(iqa.aimv2_embed, rgb) if want_embedding else None

        per_model: Dict[str, float] = {}
        for k, f in futs.items():
            v = f.result()
            if v is not None:
                per_model[k] = v

        classical = _classical_quality(rgb)
        aesthetic = per_model.get("nima")
        tech_parts = [per_model[k] for k in ("musiq", "maniqa") if k in per_model]
        technical = float(np.mean(tech_parts)) if tech_parts else None

        # Fuse into one [0,1] number. Fall back gracefully as members drop out:
        #   both axes -> weighted blend; one axis -> it (+ classical); none -> classical.
        a01 = None if aesthetic is None else (aesthetic - 1.0) / 9.0
        if a01 is not None and technical is not None:
            wsum = _W_AESTHETIC + _W_TECHNICAL
            overall = (_W_AESTHETIC * a01 + _W_TECHNICAL * technical) / (wsum or 1.0)
        elif a01 is not None:
            overall = 0.5 * a01 + 0.5 * classical
        elif technical is not None:
            overall = 0.5 * technical + 0.5 * classical
        else:
            overall = classical

        emb = emb_fut.result() if emb_fut is not None else None
        return EnsembleScore(overall=float(np.clip(overall, 0.0, 1.0)),
                             aesthetic=aesthetic, technical=technical,
                             per_model=per_model, active=list(per_model),
                             classical=classical, embedding=emb)

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# Process-wide singleton — one pool, sessions cached in model_zoo.
_ENSEMBLE: Optional[QualityEnsemble] = None


def get_ensemble() -> QualityEnsemble:
    global _ENSEMBLE
    if _ENSEMBLE is None:
        _ENSEMBLE = QualityEnsemble()
    return _ENSEMBLE


def score_image(rgb: np.ndarray, want_embedding: bool = False) -> EnsembleScore:
    """Convenience: score one image with the shared ensemble."""
    return get_ensemble().score(rgb, want_embedding=want_embedding)

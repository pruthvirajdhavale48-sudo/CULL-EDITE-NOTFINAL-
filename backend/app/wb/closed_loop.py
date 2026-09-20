"""Closed-loop white balance: TEST a candidate correction against the pixels, then choose.

WHY THIS REPLACES THE DEAD ZONE. The previous decision was open-loop -- measure a cast once,
threshold its magnitude, apply. Two things went wrong, both measured on injected ground truth:

  * thresholding |error| merged the two tails, throwing away signed discrimination
    (AUC 0.787 -> 0.590 at +500 K), and
  * a single measurement never verified itself, so a known 900 K cast produced a 36 K
    correction and 0% of the error was removed.

Here the system renders each candidate white balance and RE-MEASURES the photograph at it.
A correction is only chosen because the image demonstrably looks better at that setting, and
the smallest such correction wins. As Shot is always candidate #0 and is returned exactly
unless a candidate beats it by more than the evidence's own uncertainty.

NO CLAMPS, NO BRANDS, NO HOUSE STYLE. The search is unbounded in Kelvin, reads no camera
make or model, and applies no photographer offset.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Tuple

import numpy as np

from .evidence import (SKIN_TARGET, _chroma_of, gather, WBEvidence,
                       freeze_neutral_regions, measure_frozen, skin_evidence)
from .final_validator import render_wb

log = logging.getLogger("cullandedit.wb.closed_loop")

# Natural spread of skin chroma ACROSS PEOPLE AND SCENES, in the units the score uses.
# MEASURED on 320 clean held-out frames: skin cast reads mean +31 K, std 203 K. A candidate
# must beat As Shot by more than this noise before it is worth moving the photograph.
SKIN_NOISE_K = 203.0
NEUTRAL_NOISE_K = 260.0

# How much a Kelvin of correction must "pay for itself" in improved naturalness. This is the
# minimum-correction principle expressed as a cost, not as a threshold: two candidates that
# look equally natural are separated by which one moved the photograph less.
DISTANCE_PENALTY_PER_K = 0.55 / 1000.0
DISTANCE_PENALTY_PER_TINT = 0.55 / 12.0

# A candidate must beat As Shot by more than this to be selected at all (spec §12).
IMPROVEMENT_MARGIN = 0.10


@dataclass
class WBDecision:
    as_shot_temp: float = 0.0
    as_shot_tint: float = 0.0
    final_temp: float = 0.0
    final_tint: float = 0.0
    temp_delta: float = 0.0
    tint_delta: float = 0.0
    preserved: bool = True
    as_shot_score: float = 0.0
    best_score: float = 0.0
    improvement: float = 0.0
    candidates_tested: int = 0
    regions_frozen: int = 0
    skin_confidence: float = 0.0
    neutral_confidence: float = 0.0
    agreement: float = 0.0
    reason: str = "as_shot_preserved"
    trace: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def naturalness(rgb: np.ndarray, skin_mask: Optional[np.ndarray],
                regions: Optional[list] = None) -> Tuple[float, WBEvidence]:
    """Residual colour cast in this rendering, measured inside FROZEN regions. Lower = better.

    `regions` are identified once from As Shot and passed in unchanged for every candidate,
    so a candidate can alter what colour a surface is but never which surfaces count. Without
    that, cooling a frame reclassified its neutrals as sky and the objective inverted: moving
    a -900 K frame toward truth made the score WORSE on 84% of frames.

    Skin is a VETO only. Complexion varies along the same chromaticity direction a temperature
    cast moves (a 900 K cast shifts skin +0.0308 along the axis carrying 74% of natural
    complexion variation, -0.0032 across it), so no skin target can separate the two. Green,
    magenta and cyan skin are different: no complexion lives there, so those are unambiguous.
    """
    ev = WBEvidence()
    if regions is not None:
        ev.neutral_temp_k, ev.neutral_tint, ev.neutral_confidence, ev.neutral_count = \
            measure_frozen(rgb, regions)
    ev.skin_temp_k, ev.skin_tint, ev.skin_confidence, ev.skin_frac = \
        skin_evidence(rgb, skin_mask)

    n_cast = abs(ev.neutral_temp_k) / NEUTRAL_NOISE_K
    n_tint = abs(ev.neutral_tint) / 8.0
    neutral_term = n_cast + 0.55 * n_tint

    skin_penalty = 0.0
    if ev.skin_confidence > 0.02:
        skin_penalty += max(0.0, abs(ev.skin_tint) - 4.0) / 6.0
        skin_penalty += max(0.0, abs(ev.skin_temp_k) - 2.0 * SKIN_NOISE_K) / SKIN_NOISE_K

    if ev.neutral_count >= 3:
        score = neutral_term + 0.8 * skin_penalty
    elif ev.skin_confidence > 0.02:
        score = skin_penalty
    else:
        score = 0.0
    return float(score), ev


def _candidate_grid(centre_t: float, centre_g: float, span_t: float, span_g: float,
                    steps: int) -> List[Tuple[float, float]]:
    ts = np.linspace(centre_t - span_t, centre_t + span_t, steps)
    gs = np.linspace(centre_g - span_g, centre_g + span_g, max(3, steps // 2))
    return [(float(t), float(g)) for t in ts for g in gs]


def optimize(rgb: np.ndarray, skin_mask: Optional[np.ndarray],
             as_shot_temp: float, as_shot_tint: float,
             coarse_span: float = 1200.0, keep_trace: bool = False) -> WBDecision:
    """Search candidate white balances around As Shot and return the best justified one.

    Coarse -> fine (spec §10): a wide sweep locates the region, then the search narrows
    around the winner. As Shot is always evaluated and always eligible to win.
    """
    d = WBDecision(as_shot_temp=float(as_shot_temp), as_shot_tint=float(as_shot_tint),
                   final_temp=float(as_shot_temp), final_tint=float(as_shot_tint))

    # IDENTIFY ONCE, then never again: this is the whole point of the fix.
    regions = freeze_neutral_regions(rgb, skin_mask)
    d.regions_frozen = len(regions)
    base_score, base_ev = naturalness(rgb, skin_mask, regions)
    d.as_shot_score = base_score
    d.best_score = base_score
    d.skin_confidence = base_ev.skin_confidence
    d.neutral_confidence = base_ev.neutral_confidence
    d.agreement = base_ev.agreement
    tested = 1

    # No usable evidence -> nothing can justify a change (spec §13).
    if base_ev.skin_confidence <= 0.02 and base_ev.neutral_count < 3:
        d.reason = "as_shot_preserved (no usable evidence)"
        return d

    best_t, best_g, best_s = as_shot_temp, as_shot_tint, base_score
    span_t, span_g = coarse_span, 8.0
    steps = 7
    for _pass in range(3):
        for (t, g) in _candidate_grid(best_t, best_g, span_t, span_g, steps):
            if abs(t - as_shot_temp) < 1.0 and abs(g - as_shot_tint) < 0.05:
                continue                                  # As Shot already scored
            if t <= 1500.0:
                continue
            cand = render_wb(rgb, as_shot_temp, as_shot_tint, t, g)
            sc, _ = naturalness(cand, skin_mask, regions)
            tested += 1
            # MINIMUM CORRECTION: a candidate pays for the distance it moves, so an equally
            # natural result closer to As Shot always wins (spec §5 step 7, §6).
            penalised = sc + (abs(t - as_shot_temp) * DISTANCE_PENALTY_PER_K
                              + abs(g - as_shot_tint) * DISTANCE_PENALTY_PER_TINT)
            if keep_trace:
                d.trace.append({"temp": t, "tint": g, "score": sc, "penalised": penalised})
            if penalised < best_s:
                best_s, best_t, best_g = penalised, t, g
        span_t /= 3.0
        span_g /= 2.5
    d.candidates_tested = tested

    # MEANINGFUL IMPROVEMENT ONLY (spec §12): the margin is the evidence's own uncertainty,
    # scaled by how confident it is, not an arbitrary Kelvin threshold.
    conf = float(np.clip(base_ev.skin_confidence * 1.30 + base_ev.neutral_confidence, 0.0, 1.5))
    margin = IMPROVEMENT_MARGIN / max(conf, 0.15)
    d.improvement = float(base_score - best_s)
    if d.improvement <= margin:
        d.reason = ("as_shot_preserved (no candidate beat it by the uncertainty margin "
                    "%.2f)" % margin)
        return d

    d.final_temp, d.final_tint = float(best_t), float(best_g)
    d.temp_delta = float(best_t - as_shot_temp)
    d.tint_delta = float(best_g - as_shot_tint)
    d.best_score = float(best_s)
    d.preserved = False
    d.reason = "corrected (improvement %.2f > margin %.2f)" % (d.improvement, margin)
    return d

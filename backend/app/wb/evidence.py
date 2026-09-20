"""Pixel-evidence white balance: does THIS photograph actually need a WB change?

THE PROBLEM THIS EXISTS TO SOLVE. A regression head predicting "what temperature would the
photographer choose" answers the wrong question. Asked of a photograph whose As Shot was
already right, it still returns a number, and that number is almost never exactly As Shot --
so the frame moves. Measured on held-out shoots: 76.7% of already-correct frames were
disturbed, average movement 584 K, while only 11.5% were preserved. Gating that prediction by
a learned confidence did not fix it, because the confidence head itself only reached AUC
0.682: it cannot tell a good frame from a bad one, so no threshold placed on it can either.

WHAT THIS DOES INSTEAD. It measures the cast in the pixels and asks whether there IS one:

    skin    -- the colour of real skin, which the eye judges WB by
    neutral -- surfaces that should be grey and therefore reveal the illuminant directly
    scene   -- the global cast, the weakest evidence and treated as such

Each returns an error in (temp_delta_k, tint_delta) plus its own confidence, derived from how
much usable evidence was actually found -- not from a model's self-report. They are combined
by confidence-weighted agreement, and when the sources disagree the disagreement itself lowers
confidence, which is the mixed-lighting case (window + tungsten) behaving correctly rather
than being averaged into a wrong answer.

THE DEAD ZONE. Below a measured threshold the answer is "no change" -- not a small change,
none. That is what preserves As Shot, and it is the mechanism a confidence curve could never
provide: a curve always returns something, a dead zone returns nothing at all.

NO CLAMPS, NO BRANDS. Nothing here reads a camera make or model, and nothing bounds the output
to a Kelvin range. Both are the caller's business, and both are forbidden as hard constraints.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.wb.evidence")

# Gains converting a measured chroma imbalance into Kelvin / tint units. Shared with layer3
# so the two agree about what a given imbalance means.
TEMP_GAIN_K = 9000.0
TINT_GAIN = 260.0

# Skin chroma target: the population centre of PLAUSIBLE skin, not one person's skin. Used
# only to detect a cast, never to force every face to the same colour (spec §3).
SKIN_TARGET = np.array([0.3940, 0.3230, 0.2830], dtype=np.float64)
# How far skin chroma may sit from that centre before it counts as evidence of a cast. Real
# people under real light vary a lot; only a clear departure is a cast.
SKIN_TOLERANCE = 0.022

MIN_SKIN_FRAC = 0.004          # below this there is not enough skin to judge anything
# Below this combined confidence the frame is preserved outright: we do not know enough to
# claim a cast, and "unsure" must mean "leave the photograph alone".
MIN_DECISION_CONFIDENCE = 0.08
MIN_NEUTRAL_CANDS = 3


@dataclass
class WBEvidence:
    """Everything the decision used, so a wrong answer can be explained (spec §19)."""
    skin_temp_k: float = 0.0
    skin_tint: float = 0.0
    skin_confidence: float = 0.0
    skin_frac: float = 0.0
    neutral_temp_k: float = 0.0
    neutral_tint: float = 0.0
    neutral_confidence: float = 0.0
    neutral_count: int = 0
    scene_temp_k: float = 0.0
    scene_tint: float = 0.0
    scene_confidence: float = 0.0
    agreement: float = 0.0
    combined_temp_k: float = 0.0
    combined_tint: float = 0.0
    combined_confidence: float = 0.0
    as_shot_correctness: float = 1.0
    reason: str = "no_evidence"

    def as_dict(self) -> dict:
        return asdict(self)


def _chroma_of(px: np.ndarray) -> np.ndarray:
    s = px.sum(axis=-1, keepdims=True) + 1e-6
    return px / s


def _imbalance_to_delta(chroma: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """A chroma offset -> (temp_delta_k, tint_delta). Positive temp = warm it up."""
    br = (chroma[2] - target[2]) - (chroma[0] - target[0])
    gm = (chroma[1] - target[1]) - 0.5 * ((chroma[0] - target[0]) + (chroma[2] - target[2]))
    return float(TEMP_GAIN_K * br), float(TINT_GAIN * gm)


def skin_evidence(rgb: np.ndarray, skin_mask: Optional[np.ndarray]) -> tuple:
    """(temp_k, tint, confidence, frac) from real skin pixels only.

    Rejects the pixels that lie about skin colour: clipped highlights, near-black shadow,
    and strongly saturated pixels (lips, makeup, coloured light on skin). Confidence rises
    with how much clean skin was found AND how consistent it is across the region -- one
    cheek under a coloured practical is not evidence about the whole frame.
    """
    if skin_mask is None or skin_mask.shape != rgb.shape[:2]:
        return 0.0, 0.0, 0.0, 0.0
    m = skin_mask > 0
    frac = float(m.mean())
    if frac < MIN_SKIN_FRAC:
        return 0.0, 0.0, 0.0, frac
    px = rgb[m].reshape(-1, 3).astype(np.float64)
    mx, mn = px.max(axis=1), px.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    keep = (mx < 0.97) & (mx > 0.12) & (sat < 0.62)
    if keep.sum() < 64:
        return 0.0, 0.0, 0.0, frac
    px = px[keep]
    ch = _chroma_of(px)
    med = np.median(ch, axis=0)
    t_k, t_g = _imbalance_to_delta(med, SKIN_TARGET)
    spread = float(np.median(np.abs(ch - med).sum(axis=1)))
    consistency = float(np.clip(1.0 - spread / 0.10, 0.0, 1.0))
    coverage = float(np.clip(frac / 0.05, 0.0, 1.0))
    dist = float(np.abs(med - SKIN_TARGET).sum())
    # SEPARATION OF CONCERNS, and the bug this fixes. `strength` used to multiply the
    # measured delta, so a real cast came back shrunk: MEASURED on injected casts, a known
    # 900 K error read as 169 K and a 250 K error as 33 K -- implied gains of 5.3x and 7.7x,
    # wildly non-linear, because the attenuation grows as the cast shrinks. decide() then
    # multiplied by confidence AGAIN, so 900 K of real error produced a 36 K correction and
    # 0% of the error was removed.
    #
    # Magnitude and certainty are different questions. The delta returned here is now the
    # RAW measured cast; how sure we are that it is a cast lives in the confidence, where
    # the dead zone can act on it.
    strength = float(np.clip((dist - SKIN_TOLERANCE) / 0.030, 0.0, 1.0))
    conf = consistency * coverage * (0.25 + 0.75 * strength)
    return t_k, t_g, conf, frac


def neutral_evidence(rgb: np.ndarray, skin_mask: Optional[np.ndarray]) -> tuple:
    """(temp_k, tint, confidence, n) from surfaces that ought to be grey."""
    from .final_validator import neutral_candidates, neutral_consensus
    cands = neutral_candidates(rgb, skin_mask)
    if len(cands) < MIN_NEUTRAL_CANDS:
        return 0.0, 0.0, 0.0, len(cands)
    cons = neutral_consensus(cands)
    if cons is None:
        return 0.0, 0.0, 0.0, len(cands)
    br, gm, conf = cons
    # br/gm are already chroma differences about neutral, so they convert directly.
    return float(TEMP_GAIN_K * br), float(TINT_GAIN * gm), float(conf), len(cands)


def scene_evidence(rgb: np.ndarray) -> tuple:
    """(temp_k, tint, confidence) from the global cast. Deliberately the weakest source.

    Gray-world is wrong whenever a scene is genuinely dominated by one colour (grass, a red
    sari, a blue-lit dance floor), so its confidence is capped low and it can only ever break
    a tie between the two real sources.
    """
    px = rgb.reshape(-1, 3).astype(np.float64)
    mx = px.max(axis=1)
    keep = (mx < 0.97) & (mx > 0.06)
    if keep.sum() < 256:
        return 0.0, 0.0, 0.0
    ch = _chroma_of(px[keep])
    med = np.median(ch, axis=0)
    neutral = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    t_k, t_g = _imbalance_to_delta(med, neutral)
    colourfulness = float(np.median(np.abs(ch - neutral).sum(axis=1)))
    conf = float(np.clip(1.0 - colourfulness / 0.14, 0.0, 1.0)) * 0.35
    return t_k, t_g, conf


def gather(rgb: np.ndarray, skin_mask: Optional[np.ndarray]) -> WBEvidence:
    """Measure every source and combine them by confidence-weighted agreement."""
    ev = WBEvidence()
    ev.skin_temp_k, ev.skin_tint, ev.skin_confidence, ev.skin_frac = skin_evidence(rgb, skin_mask)
    ev.neutral_temp_k, ev.neutral_tint, ev.neutral_confidence, ev.neutral_count = \
        neutral_evidence(rgb, skin_mask)
    ev.scene_temp_k, ev.scene_tint, ev.scene_confidence = scene_evidence(rgb)

    srcs = [(ev.skin_temp_k, ev.skin_tint, ev.skin_confidence * 1.30),   # skin leads (spec §12)
            (ev.neutral_temp_k, ev.neutral_tint, ev.neutral_confidence),
            (ev.scene_temp_k, ev.scene_tint, ev.scene_confidence)]
    srcs = [(t, g, c) for t, g, c in srcs if c > 0.02]
    if not srcs:
        ev.reason = "no_usable_evidence"
        ev.as_shot_correctness = 1.0
        return ev

    wsum = sum(c for _, _, c in srcs)
    ev.combined_temp_k = sum(t * c for t, _, c in srcs) / wsum
    ev.combined_tint = sum(g * c for _, g, c in srcs) / wsum

    # DISAGREEMENT LOWERS CONFIDENCE. Two sources pointing opposite ways is the signature of
    # mixed lighting; averaging them into a confident answer is how a good frame gets ruined.
    if len(srcs) > 1:
        ts = np.array([t for t, _, _ in srcs])
        spread = float(np.abs(ts - ev.combined_temp_k).max())
        ev.agreement = float(np.clip(1.0 - spread / 900.0, 0.0, 1.0))
    else:
        ev.agreement = 0.55                       # a single source is never fully trusted
    ev.combined_confidence = float(np.clip(wsum / 1.6, 0.0, 1.0)) * ev.agreement

    mag = float(np.hypot(ev.combined_temp_k / 400.0, ev.combined_tint / 6.0))
    ev.as_shot_correctness = float(np.clip(1.0 - mag * ev.combined_confidence, 0.0, 1.0))
    ev.reason = ("skin+neutral" if ev.skin_confidence > 0.02 and ev.neutral_confidence > 0.02
                 else "skin" if ev.skin_confidence > 0.02
                 else "neutral" if ev.neutral_confidence > 0.02 else "scene")
    return ev


def decide(ev: WBEvidence, dead_zone_k: float = 120.0, dead_zone_tint: float = 2.0,
           max_fraction: float = 1.0,
           style_offset_k: float = 0.0, style_offset_tint: float = 0.0
           ) -> tuple[float, float, bool, str]:
    """(temp_delta_k, tint_delta, preserved, reason) -- the minimum required correction.

    THE DEAD ZONE IS THE POINT. When the measured cast is below what the eye would call a
    cast, the answer is exactly zero, not a small number. That is what preserves As Shot.

    Outside it, only the EXCESS beyond the dead zone is corrected, so a frame just past the
    threshold moves slightly rather than jumping the full predicted distance (spec §9).

    STYLE IS A SEPARATE, DEFAULT-OFF LAYER. `style_offset_*` exists so a future explicit
    "match this photographer" mode has somewhere to live. It is ZERO by default and must
    stay that way in production.

    MEASURED, and the reason this is not applied by default: on 1,600 held-out frames the
    photographer's own WB delta correlates with the measured cast at only r=0.241, agrees
    in SIGN just 43.4% of the time, and averages -637 K -- 81% of frames cooled, every
    scene converging on ~4700-4800 K. That is a house style, not cast correction. Baking
    it in would deliberately cool photographs whose pixels say they are already right.
    """
    t, g = ev.combined_temp_k, ev.combined_tint
    conf = ev.combined_confidence
    # Confidence gates the DECISION only. Multiplying the magnitude by it as well counted
    # the same uncertainty twice and was most of why real casts came back barely corrected.
    eff_k = abs(t)
    eff_g = abs(g)
    if conf < MIN_DECISION_CONFIDENCE:
        return style_offset_k, style_offset_tint, True, "as_shot_preserved (evidence too weak)"
    if eff_k < dead_zone_k and eff_g < dead_zone_tint:
        # Preserved. The style layer is deliberately NOT consulted here: a frame whose
        # pixels are already right must come out unchanged by default.
        return style_offset_k, style_offset_tint, True, "as_shot_preserved (cast below threshold)"

    def excess(v, dz):
        a = abs(v)
        if a <= dz:
            return 0.0
        return float(np.sign(v) * (a - dz) * max_fraction)

    return (excess(t, dead_zone_k) + style_offset_k,
            excess(g, dead_zone_tint) + style_offset_tint,
            False, "corrected (%s)" % ev.reason)


# ======================================================================================= #
# FROZEN EVIDENCE REGIONS
#
# THE BUG THIS EXISTS TO FIX. Neutral surfaces used to be re-detected on every candidate
# rendering, so the candidate white balance decided WHICH pixels counted as evidence. Cooling
# a frame makes every surface bluer, `sky_p` rose from 0.098 to 0.272, and genuine neutrals --
# a white dress, a shirt, a wall -- were reclassified as sky and dropped. The objective then
# rewarded whichever candidate discovered the most convenient evidence rather than the one
# that corrected the light.
#
# MEASURED CONSEQUENCE: moving a -900 K frame toward its known truth made the score WORSE on
# 84% of frames, so cool casts recovered 0% of their error while warm casts recovered 86%.
#
# The rule: a candidate may change what colour a surface IS. It may not change which surfaces
# EXIST. Regions are identified once, from As Shot, and frozen.
# ======================================================================================= #

@dataclass
class FrozenRegion:
    """One physical surface, identified from As Shot and never re-identified."""
    r0: int
    c0: int
    r1: int
    c1: int
    weight: float          # neutral confidence, decided from As Shot only
    sky_p: float           # sky probability, decided from As Shot only
    base_br: float
    base_v: float


def freeze_neutral_regions(rgb: np.ndarray,
                           skin_mask: Optional[np.ndarray] = None) -> List["FrozenRegion"]:
    """Identify neutral surfaces ONCE, from the As Shot pixels.

    Same admission rules as the live detector -- brightness, saturation, single-surface
    variance, sky and vegetation penalties -- but evaluated a single time. Whatever survives
    here is the evidence set for every candidate that follows.
    """
    from .final_validator import (NEUTRAL_BLOCKS, NEUTRAL_MAX_SAT, NEUTRAL_MIN_V,
                                  NEUTRAL_MAX_V, NEUTRAL_MAX_VARIANCE,
                                  NEUTRAL_MIN_CONFIDENCE)
    h, w = rgb.shape[:2]
    bh, bw = max(h // NEUTRAL_BLOCKS, 1), max(w // NEUTRAL_BLOCKS, 1)
    out: List[FrozenRegion] = []
    for r0 in range(0, h - bh + 1, bh):
        for c0 in range(0, w - bw + 1, bw):
            blk = rgb[r0:r0 + bh, c0:c0 + bw]
            if skin_mask is not None and skin_mask.shape == rgb.shape[:2]:
                if (skin_mask[r0:r0 + bh, c0:c0 + bw] > 0).mean() > 0.10:
                    continue
            px = blk.reshape(-1, 3)
            v = float(px.max(axis=1).mean())
            if not (NEUTRAL_MIN_V <= v <= NEUTRAL_MAX_V):
                continue
            if float((px.max(axis=1) > 0.995).mean()) > 0.02:
                continue
            mx, mn = px.max(axis=1), px.min(axis=1)
            sat = float(((mx - mn) / np.maximum(mx, 1e-6)).mean())
            if sat > NEUTRAL_MAX_SAT:
                continue
            s = px.sum(axis=1, keepdims=True) + 1e-6
            ch = px / s
            br = float((ch[:, 0] - ch[:, 2]).mean())
            var = float(np.hypot(ch[:, 0].std(), ch[:, 2].std()) * 10.0)
            if var > NEUTRAL_MAX_VARIANCE * 10.0:
                continue
            sky_p = float(((ch[:, 2] > ch[:, 0] + 0.02) & (ch[:, 2] > ch[:, 1])).mean())
            veg_p = float(((ch[:, 1] > ch[:, 0] + 0.015)
                           & (ch[:, 1] > ch[:, 2] + 0.015)).mean())
            conf = (1.0
                    - np.clip(sat / NEUTRAL_MAX_SAT, 0, 1) * 0.35
                    - np.clip(var / (NEUTRAL_MAX_VARIANCE * 10.0), 0, 1) * 0.25
                    - sky_p * 0.45
                    - veg_p * 0.45
                    - (0.15 if v > 0.92 else 0.0))
            if conf < NEUTRAL_MIN_CONFIDENCE:
                continue
            out.append(FrozenRegion(r0, c0, r0 + bh, c0 + bw, float(conf), sky_p, br, v))
    return out


def measure_frozen(rgb: np.ndarray, regions: List["FrozenRegion"]) -> tuple:
    """(temp_k, tint, confidence, n) measured inside the FROZEN regions.

    The regions never change; only the colour inside them does. A white dress that has gone
    blue under a cool cast stays in the evidence set and reports its blue -- which is exactly
    the signal that the cast is there.
    """
    if len(regions) < MIN_NEUTRAL_CANDS:
        return 0.0, 0.0, 0.0, len(regions)
    brs, gms, wts = [], [], []
    for g in regions:
        px = rgb[g.r0:g.r1, g.c0:g.c1].reshape(-1, 3).astype(np.float64)
        if not len(px):
            continue
        s = px.sum(axis=1, keepdims=True) + 1e-6
        ch = px / s
        brs.append(float(np.median(ch[:, 0] - ch[:, 2])))
        gms.append(float(np.median(ch[:, 1] - 0.5 * (ch[:, 0] + ch[:, 2]))))
        wts.append(g.weight)
    if len(brs) < MIN_NEUTRAL_CANDS:
        return 0.0, 0.0, 0.0, len(brs)
    brs = np.array(brs); gms = np.array(gms); wts = np.array(wts)

    def wmed(vals):
        o = np.argsort(vals)
        cw = np.cumsum(wts[o])
        return float(vals[o][int(np.searchsorted(cw, cw[-1] / 2.0))])

    br, gm = wmed(brs), wmed(gms)
    mad = float(np.median(np.abs(brs - br)))
    sem = 1.4826 * mad / max(np.sqrt(len(brs)), 1.0)
    agreement = float(np.clip(1.0 - sem / 0.020, 0.0, 1.0))
    conf = float(np.clip(wts.mean() * agreement * np.clip(len(brs) / 5.0, 0.35, 1.0), 0.0, 1.0))
    return float(TEMP_GAIN_K * br), float(TINT_GAIN * gm), conf, len(brs)

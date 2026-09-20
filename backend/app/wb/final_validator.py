"""Final WB check: judge the PHOTOGRAPH, and fall back toward As Shot when we made it worse.

Everything upstream of this decides white balance from measurements, models and priors.
None of it ever looks at what the resulting picture actually looks like, so a correction
that is defensible at every individual step can still land on a photograph that reads blue,
orange or green — and nothing notices.

This module closes that loop. It renders the frame twice, once at As Shot and once at the
proposed WB, scores both on the things a photographer actually judges — skin, neutrals,
overall cast, excess warmth — and returns a blend:

    final = lerp(as_shot, proposed, factor)

`factor` comes from how much the proposal actually IMPROVED the picture, so this is not a
binary accept/reject: a clearly better correction is taken in full, a marginal one is taken
in part, and one that makes the photograph worse is pulled back toward the camera's own
reading. As Shot is the safe harbour precisely because it is what the camera metered.

Deliberate asymmetries, all of which follow from "the photograph is the final authority":

  * A photograph whose As Shot is ALREADY good has to be beaten clearly, not marginally,
    before we move it. That is what keeps a good frame nearly untouched.
  * Warmth is not a defect. A warm frame is only penalised when the warmth has reached the
    neutrals and highlights, which is what separates "creamy" from "yellow cast".
  * Skin is never driven toward neutral grey. The target is real skin chroma, which is
    warm by nature; scoring it against grey would make every portrait clinical.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("cullandedit.wb.final_validator")

# Natural skin chroma (r, g, b normalised to sum 1), measured on correctly-balanced
# portraits. Skin is legitimately warmer than neutral, so this is the target -- not grey.
SKIN_TARGET = np.array([0.399, 0.331, 0.270], dtype=np.float64)

# How far a neutral surface may drift before it reads as a cast rather than as ambience.
NEUTRAL_TOLERANCE = 0.010
# Beyond this a warm neutral is no longer "creamy" but visibly yellow.
WARM_NEUTRAL_LIMIT = 0.030

# Skin is only believed when a real segmentation returns a plausible amount of it.
SKIN_MIN_FRAC = 0.004
SKIN_MAX_FRAC = 0.35

# A frame scoring at least this is already good; a proposal must beat it by
# GOOD_MARGIN before we are willing to move it at all (spec: minimum necessary change).
GOOD_ENOUGH = 0.80
GOOD_MARGIN = 0.03

# Score difference at which a proposal earns the whole correction, and at which it is
# rejected outright. Between them the blend is linear, so there is no cliff.
FULL_ACCEPT_DELTA = 0.10
FULL_REVERT_DELTA = -0.10


@dataclass
class WBScore:
    """How good a rendered frame looks, in [0, 1]. Higher is better."""

    overall: float = 1.0
    skin: Optional[float] = None
    neutral: Optional[float] = None
    neutral_confidence: float = 0.0
    neutral_candidates: int = 0
    white: Optional[float] = None
    cast: float = 1.0
    warmth_penalty: float = 0.0
    problems: List[str] = field(default_factory=list)

    def as_debug(self) -> dict:
        return {"overall": round(self.overall, 4),
                "skin": None if self.skin is None else round(self.skin, 4),
                "neutral": None if self.neutral is None else round(self.neutral, 4),
                "white": None if self.white is None else round(self.white, 4),
                "neutral_confidence": round(self.neutral_confidence, 4),
                "neutral_candidates": self.neutral_candidates,
                "cast": round(self.cast, 4),
                "warmth_penalty": round(self.warmth_penalty, 4),
                "problems": list(self.problems)}


# --------------------------------------------------------------------------------------- #
# Rendering a proposed white balance onto an already-rendered preview
# --------------------------------------------------------------------------------------- #

def _planck_xy(temp_k: float) -> Tuple[float, float]:
    """CIE xy of a Planckian illuminant (Kim et al. cubic approximation)."""
    t = float(np.clip(temp_k, 1667.0, 25000.0))
    if t <= 4000.0:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    return float(x), float(y)


_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]], dtype=np.float64)


def _illuminant_rgb(temp_k: float, tint: float) -> np.ndarray:
    """sRGB response to an illuminant at (temp, tint), normalised on green.

    Tint moves perpendicular to the Planckian locus in the green/magenta direction, on
    Lightroom's scale where positive is magenta. It is applied to the green channel, which
    is what the slider physically does, and never folded into the temperature.
    """
    x, y = _planck_xy(temp_k)
    xyz = np.array([x / max(y, 1e-6), 1.0, (1.0 - x - y) / max(y, 1e-6)])
    rgb = _XYZ_TO_SRGB @ xyz
    rgb = np.clip(rgb, 1e-6, None)
    rgb = rgb / rgb[1]
    if tint:
        # This is the illuminant being compensated, not the rendered colour.
        # render_wb divides source by destination: a greener destination
        # illuminant therefore produces the required magenta correction.
        rgb[1] *= float(np.clip(1.0 + tint / 900.0, 0.5, 1.5))
    return rgb


def render_wb(rgb: np.ndarray, from_temp: float, from_tint: float,
              to_temp: float, to_tint: float) -> np.ndarray:
    """The preview as it would look at (to_temp, to_tint) instead of (from_temp, from_tint).

    The preview on disk is already developed at the camera's own white balance, so what we
    need is the RATIO between the two illuminants rather than either one alone. Working in
    linear light and re-encoding afterwards keeps a large temperature move from crushing the
    highlights, which would corrupt the very neutrals the score depends on.
    """
    if (abs(to_temp - from_temp) < 1.0) and (abs(to_tint - from_tint) < 0.1):
        return rgb
    src = _illuminant_rgb(from_temp, from_tint)
    dst = _illuminant_rgb(to_temp, to_tint)
    gain = src / dst
    gain = gain / gain[1]                       # exposure-neutral: green is untouched
    lin = np.clip(rgb, 0.0, 1.0) ** 2.2
    out = np.clip(lin * gain.reshape(1, 1, 3), 0.0, 1.0) ** (1.0 / 2.2)
    return out.astype(np.float32)


# --------------------------------------------------------------------------------------- #
# Scoring a rendered frame
# --------------------------------------------------------------------------------------- #

def _chroma(mean_rgb: np.ndarray) -> np.ndarray:
    return mean_rgb / (mean_rgb.sum() + 1e-6)


# --- neutral candidates ----------------------------------------------------------------
# The frame is divided into blocks and each block is judged as a SURFACE, then a robust
# consensus is taken across the survivors. The previous detector pooled every low-saturation
# pixel in the frame into one average, which is why it failed hardest outdoors: measured at
# the photographer-approved white balance its outdoor "neutral" set read br +0.0064 -- warm
# sunlit stone, render and ground rather than anything neutral -- so minimising its chroma
# distance drove the score to cool the photograph, the -296 K outdoor bias.
#
# Note what the same measurement ruled OUT: sky-like pixels were 21% of the outdoor neutral
# set but 26-30% of the flash and indoor sets, so blue sky was not what made outdoor
# different. The contamination is warm surfaces, which is what the consensus below rejects.
# MEASURED sweep on 100 held-out wedding frames, scoring how often removing a known 900 K
# cast actually REDUCED the measured neutral cast ("guidance ok"):
#     blocks= 6 sat<0.22 conf>0.20   coverage 41%   guidance 76%
#     blocks=14 sat<0.45 conf>0.06   coverage 91%   guidance 88%
# The wide setting was WRONG once regions became frozen, and the reason is bias, not
# coverage. Re-measured as a frozen evidence set, a CLEAN frame reads as a cast:
#     sat<0.45 conf>0.06 -> 40.8 regions, clean-frame bias +538 K
#     sat<0.22 conf>0.20 -> 21.6 regions, clean-frame bias +203 K
#     sat<0.12 conf>0.35 -> 13.8 regions, clean-frame bias  +27 K   <- chosen
# Admitting warm materials (wood, beige walls, cream fabric) puts a standing warm reading in
# the evidence, and the optimiser dutifully cools every photograph to cancel it -- measured
# as a -889 to -1422 K move on frames that needed nothing. Per-candidate re-detection used to
# hide this by quietly dropping those blocks; frozen regions cannot, so the admission rule
# has to be right. Response stays symmetric at the tight setting (+289 K / -378 K for a
# +/-900 K cast) with ~14 independent surfaces per frame.
# A finer grid finds the white dress, the shirt, the wall and the tablecloth that a coarse
# 6x6 grid straddled and rejected as "mixed". Quality goes UP rather than down, because the
# weighted median has more independent surfaces to work from and one contaminated block can
# no longer swing it. This is what takes neutral evidence from a 22%-of-frames anchor to a
# usable primary signal on nearly every photograph.
NEUTRAL_BLOCKS = 14                # finer grid: finds dresses, shirts, walls, tablecloths
NEUTRAL_MAX_SAT = 0.12
NEUTRAL_MIN_V, NEUTRAL_MAX_V = 0.12, 0.99
NEUTRAL_MAX_VARIANCE = 0.12       # a block must be ONE surface, not a mixture
NEUTRAL_MIN_CONFIDENCE = 0.35
NEUTRAL_MIN_CANDIDATES = 3         # one region never decides a white balance


@dataclass
class NeutralCandidate:
    br: float
    gm: float
    confidence: float
    row: int
    col: int
    sky_p: float
    veg_p: float


def neutral_candidates(rgb: np.ndarray,
                       skin: Optional[np.ndarray] = None) -> List[NeutralCandidate]:
    """Blocks that plausibly show a neutral SURFACE, each with a confidence.

    Confidence is positive neutral evidence minus contamination penalties, so a block that
    looks neutral only because it is a patch of pale sky or bleached foliage scores low and
    cannot drag the consensus.
    """
    h, w = rgb.shape[:2]
    bh, bw = max(h // NEUTRAL_BLOCKS, 1), max(w // NEUTRAL_BLOCKS, 1)
    out: List[NeutralCandidate] = []
    for r0 in range(0, h - bh + 1, bh):
        for c0 in range(0, w - bw + 1, bw):
            blk = rgb[r0:r0 + bh, c0:c0 + bw]
            if skin is not None and skin.shape == rgb.shape[:2]:
                if (skin[r0:r0 + bh, c0:c0 + bw] > 0).mean() > 0.10:
                    continue                              # skin is never a neutral
            px = blk.reshape(-1, 3)
            v = float(px.max(axis=1).mean())
            if not (NEUTRAL_MIN_V <= v <= NEUTRAL_MAX_V):
                continue
            if float((px.max(axis=1) > 0.995).mean()) > 0.02:
                continue                                  # clipped / specular
            mx, mn = px.max(axis=1), px.min(axis=1)
            sat = float(((mx - mn) / np.maximum(mx, 1e-6)).mean())
            if sat > NEUTRAL_MAX_SAT:
                continue
            s = px.sum(axis=1, keepdims=True) + 1e-6
            ch = px / s
            br = float((ch[:, 0] - ch[:, 2]).mean())
            gm = float((ch[:, 1] - 0.5 * (ch[:, 0] + ch[:, 2])).mean())
            # One surface, not a boundary between two: chroma must be consistent inside.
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
                    - (0.15 if v > 0.92 else 0.0))          # near-white is often blown
            if conf < NEUTRAL_MIN_CONFIDENCE:
                continue
            out.append(NeutralCandidate(br, gm, float(conf), r0 // bh, c0 // bw, sky_p, veg_p))
    return out


def neutral_consensus(cands: List[NeutralCandidate]) -> Optional[Tuple[float, float, float]]:
    """(br, gm, confidence) agreed across candidates, or None when evidence is too thin.

    A weighted MEDIAN, never a mean: one contaminated surface must not be able to move the
    result, which is exactly what an average let it do.
    """
    if len(cands) < NEUTRAL_MIN_CANDIDATES:
        return None
    wts = np.array([c.confidence for c in cands], dtype=float)

    def wmed(vals: np.ndarray) -> float:
        order = np.argsort(vals)
        v, cw = vals[order], np.cumsum(wts[order])
        return float(v[int(np.searchsorted(cw, cw[-1] / 2.0))])

    brs = np.array([c.br for c in cands])
    br = wmed(brs)
    gm = wmed(np.array([c.gm for c in cands]))

    # CONFIDENCE IN THE MEDIAN, NOT THE SPREAD OF THE SAMPLE.
    #
    # This used to be `1 - std(br)/0.03`, which punished having MORE evidence: a finer
    # candidate grid finds a white dress AND a grey suit AND a wall, whose individual
    # chromas legitimately differ, so the raw std grew and confidence collapsed to zero on
    # exactly the frames with the richest evidence. MEASURED after widening the grid:
    # median 17 candidates per frame, yet neutral_confidence read 0.0000 on 90% of frames,
    # which silently disabled the whole neutral anchor.
    #
    # What matters is how well those candidates pin down their MEDIAN, and that improves
    # with count: the standard error of a median falls as 1/sqrt(n). A robust MAD replaces
    # std so one contaminated surface cannot inflate it either.
    mad = float(np.median(np.abs(brs - br))) if len(brs) else 0.0
    sem = 1.4826 * mad / max(np.sqrt(len(brs)), 1.0)
    # Scale CALIBRATED on 80 held-out frames, trading neutral coverage against how often
    # removing a known 900 K cast actually reduced the measured neutral cast:
    #     sem/0.006 -> coverage 28%  guidance 100%
    #     sem/0.012 -> coverage 52%  guidance  98%
    #     sem/0.020 -> coverage 70%  guidance  93%   <- chosen
    #     sem/0.045 -> coverage 74%  guidance  88%
    # 0.020 buys most of the available coverage while the anchor is still right 93% of the
    # time; past it coverage flattens and only accuracy is given away.
    agreement = float(np.clip(1.0 - sem / 0.020, 0.0, 1.0))
    conf = float(np.clip(np.mean(wts) * agreement
                         * np.clip(len(cands) / 5.0, 0.35, 1.0), 0.0, 1.0))
    return br, gm, conf


# --- SEMANTIC neutral candidates -------------------------------------------------------
# The measured failure was warm surfaces -- stone, beige walls, sunlit ground -- passing as
# neutral because their chroma is low and uniform. No pixel statistic separates "uniformly
# beige" from "uniformly grey", so the fix has to know WHAT the surface is.
#
# The segmentation already loaded for skin is CelebAMask-HQ face parsing, so its useful
# classes here are exact and limited: cloth (16) is a real neutral candidate -- a white
# shirt, a grey suit, a wedding dress -- while skin, neck, hair and hat are explicit
# rejections. Everything else, walls and sky and vegetation included, is one undifferentiated
# `background` class, so this model CANNOT tell a grey wall from a beige one. That limit is
# why the warm-surface penalty below still matters, and why semantic mode deliberately
# refuses to guess about background at all.
# Which neutral detector the score uses. "legacy" is the default because it is the only one
# the photographer-approved calibration showed to work; the others exist to be A/B tested.
NEUTRAL_DETECTOR_MODE = os.environ.get("CULLEDIT_WB_NEUTRAL_MODE", "legacy")

BISENET_CLOTH = 16
BISENET_REJECT = (1, 10, 14, 17, 18)      # skin, nose, neck, hair, hat

CLOTH_MIN_FRAC = 0.004
CLOTH_MAX_SAT = 0.18
CLOTH_MIN_V, CLOTH_MAX_V = 0.20, 0.97
# A cream or beige garment is uniformly warm, and uniformity is exactly what a
# pixel-statistics detector mistakes for evidence of neutral light. Past this, the garment
# is treated as a coloured material rather than a white reference.
WARM_SURFACE_BR = 0.045


def _bisenet_parse(path: str) -> Optional[np.ndarray]:
    """Full class map at 256x256, or None. Same session layer3 already uses."""
    from .. import model_zoo
    sess = model_zoo.load_onnx("bisenet_parse")
    if sess is None:
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        parse = sess.run(None, {sess.get_inputs()[0].name: chw})[0][0].argmax(axis=0)
        m = Image.fromarray(parse.astype(np.uint8)).resize((256, 256), Image.NEAREST)
        return np.asarray(m)
    except Exception as exc:                                  # pragma: no cover
        log.debug("BiSeNet parse failed: %s", exc)
        return None


def semantic_neutral_candidates(preview_path: str,
                                rgb: np.ndarray) -> List["NeutralCandidate"]:
    """Neutral candidates drawn from CLOTHING, then filtered on their own pixels.

    Semantic eligibility is necessary but never sufficient (spec §2/§4): a garment still has
    to be low-chroma, bright enough, unclipped and internally consistent, and a persistently
    warm one is rejected as cream or beige rather than accepted as a warm-lit white.
    """
    parse = _bisenet_parse(preview_path)
    if parse is None or parse.shape != rgb.shape[:2]:
        return []
    cloth = parse == BISENET_CLOTH
    if float(cloth.mean()) < CLOTH_MIN_FRAC:
        return []
    reject = np.isin(parse, BISENET_REJECT)

    h, w = rgb.shape[:2]
    bh, bw = max(h // NEUTRAL_BLOCKS, 1), max(w // NEUTRAL_BLOCKS, 1)
    out: List[NeutralCandidate] = []
    for r0 in range(0, h - bh + 1, bh):
        for c0 in range(0, w - bw + 1, bw):
            sel = cloth[r0:r0 + bh, c0:c0 + bw]
            # Measured: requiring a block to be 60% garment left only 6 of the 37 frames
            # that HAD usable clothing. Only the cloth pixels inside the block are sampled
            # anyway, so the block merely has to contain a worthwhile piece of one.
            if sel.mean() < 0.25:
                continue
            if reject[r0:r0 + bh, c0:c0 + bw].mean() > 0.05:
                continue
            px = rgb[r0:r0 + bh, c0:c0 + bw][sel]
            if px.shape[0] < 60:
                continue
            v = float(px.max(axis=1).mean())
            if not (CLOTH_MIN_V <= v <= CLOTH_MAX_V):
                continue
            if float((px.max(axis=1) > 0.995).mean()) > 0.02:
                continue
            mx, mn = px.max(axis=1), px.min(axis=1)
            sat = float(((mx - mn) / np.maximum(mx, 1e-6)).mean())
            if sat > CLOTH_MAX_SAT:
                continue
            ch = px / (px.sum(axis=1, keepdims=True) + 1e-6)
            br = float((ch[:, 0] - ch[:, 2]).mean())
            gm = float((ch[:, 1] - 0.5 * (ch[:, 0] + ch[:, 2])).mean())
            var = float(np.hypot(ch[:, 0].std(), ch[:, 2].std()))
            warm = float(np.clip((abs(br) - WARM_SURFACE_BR) / 0.04, 0.0, 1.0))
            conf = (1.0
                    - np.clip(sat / CLOTH_MAX_SAT, 0, 1) * 0.30
                    - np.clip(var / 0.02, 0, 1) * 0.25
                    - warm * 0.60)
            if conf < NEUTRAL_MIN_CONFIDENCE:
                continue
            out.append(NeutralCandidate(br, gm, float(conf), r0 // bh, c0 // bw, 0.0, 0.0))
    return out


def _neutral_mask(rgb: np.ndarray, skin: Optional[np.ndarray]) -> np.ndarray:
    """Pixels that plausibly ARE neutral: bright, unsaturated, and not skin.

    Deliberately conservative. A saturated white-ish object is usually a coloured flower,
    a warm decorative light or a painted wall, and treating any of those as a grey card is
    how a WB check talks itself into a cast that is really the decor.
    """
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    mask = (mx > 0.45) & (mx < 0.995) & (sat < 0.16)
    if skin is not None and skin.shape == mask.shape:
        mask &= ~(skin > 0)
    return mask


def score_frame(rgb: np.ndarray, skin_mask: Optional[np.ndarray] = None,
                preview_path: Optional[str] = None) -> WBScore:
    """Judge one rendered frame's white balance on its own pixels."""
    out = WBScore()
    parts: List[Tuple[float, float]] = []          # (score, weight)

    # --- skin: reported, but it does NOT vote --------------------------------------
    # CALIBRATED ON 364 photographer-approved frames (33 cameras, 72 lenses). Ranking the
    # approved white balance by absolute skin chroma succeeded 6.5% of the time against
    # 14.3% for chance -- worse than guessing -- and pulled +488 K warm. The reason is
    # structural: a fixed skin target cannot separate the subject's own complexion from the
    # illuminant, so it reads a darker or fairer person as a colour cast. It stays here as
    # a GUARD that names gross failures, and carries zero weight in the score.
    if skin_mask is not None and skin_mask.any():
        mean = rgb[skin_mask > 0].reshape(-1, 3).mean(axis=0)
        c = _chroma(mean)
        d = c - SKIN_TARGET
        dist = float(np.hypot(d[0] - d[2], d[1] - 0.5 * (d[0] + d[2])))
        # Wide on purpose. Skin under warm light IS warm, and a tight tolerance scored a
        # correctly-balanced church interior at 0.0 -- the "warm equals wrong" mistake this
        # whole layer exists to avoid.
        out.skin = float(np.clip(1.0 - dist / 0.14, 0.0, 1.0))
        if d[0] - d[2] > 0.10:
            out.problems.append("skin_too_orange")
        if d[2] - d[0] > 0.07:
            out.problems.append("skin_too_blue")
        if d[1] - 0.5 * (d[0] + d[2]) > 0.025:
            out.problems.append("skin_too_green")
        elif d[1] - 0.5 * (d[0] + d[2]) < -0.025:
            out.problems.append("skin_too_magenta")

    # --- neutrals ---------------------------------------------------------------------
    # Detector selected by NEUTRAL_DETECTOR_MODE (spec §18): "legacy" (default, and the
    # only one measured to work), "semantic" (clothing via BiSeNet), or "hybrid" (semantic
    # when it has evidence, legacy otherwise).
    #
    # MEASURED, and the result was not what was expected. The block-consensus detector
    # below (neutral_candidates / neutral_consensus) was built to replace this pooled mask
    # and was evaluated on the SAME 364 photographer-approved frames, in two threshold
    # configurations. Both were worse:
    #
    #     pooled mask (this code)   n=190  exact 28.4%  better/worse 69.8%  bias -149 K
    #     consensus, strict         n=  8  exact  0.0%  better/worse 29.2%  bias -488 K
    #     consensus, loosened       n=  5  exact 20.0%  better/worse 70.0%  bias -220 K
    #     consensus + white         n= 88  exact 25.0%  better/worse 66.7%  bias -306 K
    #
    # The consensus found NO usable candidate on 44% of frames (median confidence 0.00) and
    # made the outdoor bias worse, not better (-296 K -> -477 K). Judging blocks as whole
    # surfaces is the right idea, but a real photograph's neutral chroma varies more between
    # blocks than the agreement term tolerates, so the confidence collapses and the little
    # evidence that survives is not representative. The pooled mask stays until a detector
    # is measured to beat it.
    br = gm = None
    if NEUTRAL_DETECTOR_MODE in ("semantic", "hybrid") and preview_path:
        sem = semantic_neutral_candidates(preview_path, rgb)
        out.neutral_candidates = len(sem)
        cons = neutral_consensus(sem)
        if cons is not None:
            br, gm = cons[0], cons[1]
            out.neutral_confidence = cons[2]
    if br is None and NEUTRAL_DETECTOR_MODE != "semantic":
        nm = _neutral_mask(rgb, skin_mask)
        if nm.sum() >= 64:
            c = _chroma(rgb[nm].reshape(-1, 3).mean(axis=0))
            br = c[0] - c[2]                        # + = warm, - = cool
            gm = c[1] - 0.5 * (c[0] + c[2])         # + = green, - = magenta
    if br is not None:
        dist = float(np.hypot(br, gm))
        out.neutral = float(np.clip(1.0 - max(0.0, dist - NEUTRAL_TOLERANCE) / 0.05, 0.0, 1.0))
        # The strongest single signal in the calibration: 28.4% exact against 14.3% chance.
        parts.append((out.neutral, 0.7))
        if br > WARM_NEUTRAL_LIMIT:
            out.problems.append("neutrals_yellow")
            out.warmth_penalty = float(np.clip((br - WARM_NEUTRAL_LIMIT) / 0.04, 0.0, 1.0))
        elif br < -WARM_NEUTRAL_LIMIT:
            out.problems.append("neutrals_blue")
        if gm > 0.020:
            out.problems.append("neutrals_green")
        elif gm < -0.020:
            out.problems.append("neutrals_magenta")

    # --- whites: the brightest unsaturated surfaces ------------------------------------
    # Second real signal in the calibration: 23.3% exact against 14.3% chance. Measured on
    # a tighter population than the neutral term (a frame may contain no white at all), so
    # it supports rather than leads.
    mx = rgb.max(axis=2)
    sat = (mx - rgb.min(axis=2)) / np.maximum(mx, 1e-6)
    wm = (mx > np.percentile(mx, 92)) & (sat < 0.22)
    if skin_mask is not None and skin_mask.shape == wm.shape:
        wm &= ~(skin_mask > 0)
    if wm.sum() >= 32:
        c = _chroma(rgb[wm].reshape(-1, 3).mean(axis=0))
        wd = float(np.hypot(c[0] - c[2], c[1] - 0.5 * (c[0] + c[2])))
        out.white = float(np.clip(1.0 - max(0.0, wd - NEUTRAL_TOLERANCE) / 0.05, 0.0, 1.0))
        parts.append((out.white, 0.3))

    # --- overall cast: reported, but it does NOT vote ---------------------------------
    # Also calibrated away: 9.6% exact against 14.3% chance, pulling -436 K cool. A
    # whole-frame average measures what the scene CONTAINS -- foliage, a red dress, warm
    # walls -- far more than it measures white balance, so letting it vote made the score
    # worse than chance overall. Kept as a diagnostic only.
    mean = rgb.reshape(-1, 3).mean(axis=0)
    c = _chroma(mean)
    cast = float(np.hypot(c[0] - c[2], c[1] - 0.5 * (c[0] + c[2])))
    out.cast = float(np.clip(1.0 - max(0.0, cast - 0.06) / 0.30, 0.0, 1.0))

    total_w = sum(w for _, w in parts) or 1.0
    out.overall = float(sum(s * w for s, w in parts) / total_w)
    out.overall = float(np.clip(out.overall - 0.15 * out.warmth_penalty, 0.0, 1.0))
    return out


# --------------------------------------------------------------------------------------- #
# The decision
# --------------------------------------------------------------------------------------- #

def revert_factor(as_shot_score: float, corrected_score: float) -> float:
    """How much of the proposed correction to keep, in [0, 1].

    Continuous on purpose (spec: not a binary accept/reject). A proposal that clearly
    improves the photograph is taken whole; one that clearly harms it is dropped; in
    between it is taken in proportion. An As Shot that is already good raises the bar,
    which is what keeps a well-balanced frame nearly untouched.
    """
    delta = corrected_score - as_shot_score
    if as_shot_score >= GOOD_ENOUGH:
        delta -= GOOD_MARGIN
    if delta >= FULL_ACCEPT_DELTA:
        return 1.0
    if delta <= FULL_REVERT_DELTA:
        return 0.0
    return float(np.clip((delta - FULL_REVERT_DELTA)
                         / (FULL_ACCEPT_DELTA - FULL_REVERT_DELTA), 0.0, 1.0))


def validate(preview_path: Optional[str],
             as_shot_temp: float, as_shot_tint: float,
             proposed_temp: float, proposed_tint: float) -> Tuple[float, float, dict]:
    """Judge the proposal against As Shot and return the WB to actually use.

    Returns (final_temp, final_tint, debug). Fails open: with no readable preview the
    proposal is returned untouched, because refusing to decide must never be worse than
    not having run at all.
    """
    from . import layer3

    info: Dict[str, object] = {"validated": False}
    if not preview_path or (abs(proposed_temp - as_shot_temp) < 1.0
                            and abs(proposed_tint - as_shot_tint) < 0.1):
        return proposed_temp, proposed_tint, info

    rgb = layer3._load_rgb(preview_path)
    if rgb is None:
        return proposed_temp, proposed_tint, info

    # Skin evidence is used ONLY when a real segmentation found it. layer3's YCbCr
    # fallback exists to nudge a correction and is far too loose to JUDGE one: measured on
    # these very frames it returned 18.7% of a night-time cityscape and 21.9% of a warm
    # reception as "skin", picking up lit walls and blue glass, which scored a perfectly
    # good photograph at 0.0 and would have licensed a 2000 K swing to "fix" it. An
    # implausible fraction is discarded for the same reason.
    skin, skin_frac = None, 0.0
    try:
        bmask = layer3._skin_mask_bisenet(preview_path)
        if bmask is not None:
            frac = float(np.asarray(bmask).mean())
            if SKIN_MIN_FRAC <= frac <= SKIN_MAX_FRAC:
                skin, skin_frac = bmask, frac
    except Exception:                                    # pragma: no cover - defensive
        skin, skin_frac = None, 0.0

    base = score_frame(rgb, skin, preview_path)
    cand_rgb = render_wb(rgb, as_shot_temp, as_shot_tint, proposed_temp, proposed_tint)
    cand = score_frame(cand_rgb, skin, preview_path)

    factor = revert_factor(base.overall, cand.overall)
    final_temp = as_shot_temp + (proposed_temp - as_shot_temp) * factor
    final_tint = as_shot_tint + (proposed_tint - as_shot_tint) * factor

    info = {
        "validated": True,
        "as_shot_score": round(base.overall, 4),
        "corrected_score": round(cand.overall, 4),
        "revert_factor": round(factor, 4),
        "skin_frac": round(float(skin_frac), 4),
        "as_shot_problems": base.problems,
        "corrected_problems": cand.problems,
        "score_as_shot": base.as_debug(),
        "score_corrected": cand.as_debug(),
        "proposed_temp": round(proposed_temp, 1),
        "proposed_tint": round(proposed_tint, 2),
        "reason": _reason(base, cand, factor),
    }
    return final_temp, final_tint, info


def _reason(base: WBScore, cand: WBScore, factor: float) -> str:
    if factor >= 0.999:
        return "correction clearly improves the photograph"
    if factor <= 0.001:
        return "correction makes the photograph worse; reverted to As Shot"
    if base.overall >= GOOD_ENOUGH:
        return "As Shot already good; only a conservative part of the correction kept"
    return "correction helps somewhat; kept in proportion"

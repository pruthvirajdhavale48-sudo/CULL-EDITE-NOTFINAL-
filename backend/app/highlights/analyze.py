"""Where is this photo blown out, and how badly?

Four signals, because no single one is enough:

  RGB clipping    a pixel at 255,255,255 has lost its data. But a channel can clip on
                  its own — a saturated red uplighter blows the red channel while green
                  and blue still carry detail — so channels are counted separately.
  luminance       how bright, perceptually. A pixel can be near-white without clipping,
                  and that is still a highlight worth recovering.
  local contrast  separates a blown REGION from a blown SPECK. A window has thousands of
                  bright pixels sitting flat next to each other; a sequin is two bright
                  pixels surrounded by dark fabric. The speck is a specular reflection and
                  must be left alone — pulling it down makes jewellery look grey and dead.
  saturation      a blown sky or window is bright AND desaturated (the colour is washed
                  out of it). A bright, saturated red dress is not clipped, it is red.

The output is a per-pixel severity map in [0, 1] and a set of connected REGIONS, because
recovery is decided region by region: a photo can have a blown window that needs -1.0 EV
and a correctly-exposed bride in the same frame.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("cullandedit.highlights.analyze")

# A channel at or above this (0-255) has clipped.
CLIP_LEVEL = 250.0
# Luminance at which a pixel starts to count as a highlight at all.
HIGHLIGHT_FLOOR = 0.72
# ...and where it is unambiguously blown.
HIGHLIGHT_CEIL = 0.97
# Above this saturation a bright pixel is a colour, not a blown highlight.
SATURATED = 0.45
# A region smaller than this fraction of the frame is a speck (sequin, catchlight,
# candle flame) — recovering it is what makes jewellery look grey.
MIN_REGION_FRAC = 0.0015
# Local standard deviation above which a bright pixel is an isolated glint rather than a
# flat blown area.
SPECULAR_STD = 0.16


@dataclass
class Region:
    """One connected blown area."""
    mask: np.ndarray                     # bool, full-frame
    area_frac: float
    severity: float                      # 0..1, how badly this region is blown
    clipped_frac: float                  # share of the region that is truly clipped
    centroid: Tuple[float, float]        # normalised (x, y)
    bbox: Tuple[float, float, float, float]   # normalised (l, t, r, b)
    mean_lum: float
    mean_sat: float
    is_specular: bool = False
    label: str = "highlight"             # set by classify.py
    protected_frac: float = 0.0          # how much of it is skin/dress/etc.
    # What share of the Lightroom mask we'll actually get (a whole Background, a whole Sky)
    # is genuinely blown. Exposure is scaled by this — see lrmask.build_correction.
    mask_blown_share: float = 1.0


@dataclass
class Analysis:
    luminance: np.ndarray
    severity: np.ndarray                 # per-pixel, 0..1
    regions: List[Region] = field(default_factory=list)
    blown_frac: float = 0.0              # share of the whole frame that is blown
    protected_blown_frac: float = 0.0    # blown, but belongs to a person — left alone
    shape: Tuple[int, int] = (0, 0)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luma. Perceptual, so a blown sky and a blown white dress both register."""
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])


def _saturation(rgb: np.ndarray) -> np.ndarray:
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


def _local_std(gray: np.ndarray, k: int = 9) -> np.ndarray:
    """Local contrast — the thing that tells a window from a sequin."""
    import cv2
    mean = cv2.blur(gray, (k, k))
    sq = cv2.blur(gray * gray, (k, k))
    return np.sqrt(np.maximum(sq - mean * mean, 0.0))


def analyze(bgr: np.ndarray, protection: Optional[np.ndarray] = None) -> Analysis:
    """Build the severity map and split it into regions.

    `protection` (1 = never touch) is subtracted BEFORE the regions are found, and that
    ordering is the whole ballgame. Finding regions first and then asking "how protected
    is this one on average?" fails on exactly the photo this feature exists for: a blown
    window directly behind a groom in a white kurta is ONE connected bright blob. Averaged,
    it comes out half-protected, slips under any veto, and -1 EV lands on his chest.

    Cut the people out first and the same blob becomes what it really is — a window, and a
    kurta, separately. The window gets recovered; the kurta is never even a candidate.
    """
    import cv2

    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    lum = _luminance(rgb)
    sat = _saturation(rgb)
    H, W = lum.shape

    # --- clipping, per channel -------------------------------------------------
    # Counted per channel: a stage light can blow red alone while green and blue still
    # hold detail, and that IS recoverable.
    clip = (bgr.astype(np.float32) >= CLIP_LEVEL)
    n_clipped = clip.sum(axis=2).astype(np.float32)      # 0..3 channels gone
    fully_clipped = n_clipped >= 3

    # --- how far into the highlights each pixel is ------------------------------
    # Smoothstep rather than a hard cut, so the severity map has no edges of its own —
    # a threshold here would print itself onto the final mask as a visible contour.
    t = np.clip((lum - HIGHLIGHT_FLOOR) / (HIGHLIGHT_CEIL - HIGHLIGHT_FLOOR), 0.0, 1.0)
    lum_term = t * t * (3.0 - 2.0 * t)

    # A bright but strongly coloured pixel is a colour, not a blown highlight.
    sat_gate = np.clip(1.0 - (sat - SATURATED) / (1.0 - SATURATED), 0.0, 1.0)

    severity = np.clip(lum_term * sat_gate + 0.35 * (n_clipped / 3.0), 0.0, 1.0)
    severity[fully_clipped] = 1.0
    severity = cv2.GaussianBlur(severity, (0, 0), 2.0)

    # --- regions ---------------------------------------------------------------
    std = _local_std(lum)
    blown_all = severity > 0.35

    # Everything the subject owns is removed from candidacy here, before a single region
    # exists. What survives is only what we are allowed to touch.
    if protection is not None and protection.size:
        actionable = blown_all & (protection < 0.5)
    else:
        actionable = blown_all

    blown_u8 = actionable.astype(np.uint8)
    # Close small gaps so a window mullion doesn't split one window into six regions.
    # Opening first removes the one-pixel fringe left along a subject's cut-out edge,
    # which would otherwise become a rash of slivers hugging every person.
    blown_u8 = cv2.morphologyEx(blown_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blown_u8 = cv2.morphologyEx(blown_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, labels, stats, cents = cv2.connectedComponentsWithStats(blown_u8, connectivity=8)
    frame_area = float(H * W)
    regions: List[Region] = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        area_frac = area / frame_area
        m = labels == i
        mean_std = float(std[m].mean())

        # A tiny, high-contrast blob is a specular glint: a ring, a sequin, a catchlight,
        # a candle. It is SUPPOSED to be pure white. Recovering it turns metal grey.
        is_spec = area_frac < MIN_REGION_FRAC and mean_std > SPECULAR_STD
        if area_frac < MIN_REGION_FRAC and not is_spec:
            continue                     # too small to matter either way
        if is_spec:
            continue                     # never recover a specular

        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        regions.append(Region(
            mask=m,
            area_frac=area_frac,
            severity=float(severity[m].mean()),
            clipped_frac=float(fully_clipped[m].mean()),
            centroid=(float(cents[i][0] / W), float(cents[i][1] / H)),
            bbox=(x / W, y / H, (x + w) / W, (y + h) / H),
            mean_lum=float(lum[m].mean()),
            mean_sat=float(sat[m].mean()),
            is_specular=False,
        ))

    regions.sort(key=lambda r: -r.area_frac)

    # What we deliberately walked away from, for the report and the debug overlay: bright
    # areas that belong to a person. This is usually the dress, and it is usually the
    # brightest thing in the frame.
    protected_blown = 0.0
    if protection is not None and protection.size:
        protected_blown = float((blown_all & (protection >= 0.5)).mean())

    return Analysis(luminance=lum, severity=severity, regions=regions,
                    blown_frac=float(blown_all.mean()),
                    protected_blown_frac=protected_blown, shape=(H, W))

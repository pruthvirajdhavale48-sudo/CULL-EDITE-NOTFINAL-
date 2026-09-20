"""Camera neutral -> (Temperature, Tint), the way Lightroom derives them.

Until now the pipeline read white balance out of Canon's MakerNote tags
(`ColorTempAsShot` / `ColorTempMeasured`). That has two consequences:

  * **Tint never existed.** Canon reports a colour temperature but no tint, so the
    resolver anchored tint at a hard-coded 0.0 and could only nudge it +-10. The
    photographer's own edits run from -52 to +46 with a median of +6, so essentially
    every photo was being handed the wrong tint.
  * **It is Canon-only.** On a Nikon or Sony body those tags are absent, the anchor
    falls back to a 5500 K default, and every photo in the shoot gets identical white
    balance — the exact failure that made photos come out uniformly blue.

Both disappear if we stop asking the vendor and compute WB from the RAW itself. Every
RAW records the neutral it was shot at (the WB multipliers) and every camera has a
known sensor->XYZ matrix. Together those give the chromaticity of the light the camera
metered, and chromaticity -> (CCT, tint) is standard colorimetry:

    camera neutral -> XYZ -> CIE 1960 (u, v) -> nearest point on the Planckian locus
                                                 |            |
                                                 CCT       distance along the isotherm
                                                           = tint (green <-> magenta)

Robertson's method is used for the locus search, which is what Adobe's own DNG SDK
does, so the numbers land where Lightroom puts them rather than merely near them.
"""
from __future__ import annotations

import logging
import math
from typing import Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("cullandedit.wb.kelvin")

# Robertson's 31 isotherms: (reciprocal megakelvin, u, v, slope). The classic table —
# it is the reference implementation of CCT from chromaticity, and Adobe uses it too.
_ROBERTSON = [
    (0.0, 0.18006, 0.26352, -0.24341), (10.0, 0.18066, 0.26589, -0.25479),
    (20.0, 0.18133, 0.26846, -0.26876), (30.0, 0.18208, 0.27119, -0.28539),
    (40.0, 0.18293, 0.27407, -0.30470), (50.0, 0.18388, 0.27709, -0.32675),
    (60.0, 0.18494, 0.28021, -0.35156), (70.0, 0.18611, 0.28342, -0.37915),
    (80.0, 0.18740, 0.28668, -0.40955), (90.0, 0.18880, 0.28997, -0.44278),
    (100.0, 0.19032, 0.29326, -0.47888), (125.0, 0.19462, 0.30141, -0.58204),
    (150.0, 0.19962, 0.30921, -0.70471), (175.0, 0.20525, 0.31647, -0.84901),
    (200.0, 0.21142, 0.32312, -1.0182), (225.0, 0.21807, 0.32909, -1.2168),
    (250.0, 0.22511, 0.33439, -1.4512), (275.0, 0.23247, 0.33904, -1.7298),
    (300.0, 0.24010, 0.34308, -2.0637), (325.0, 0.24792, 0.34655, -2.4681),
    (350.0, 0.25591, 0.34951, -2.9641), (375.0, 0.26400, 0.35200, -3.5814),
    (400.0, 0.27218, 0.35407, -4.3633), (425.0, 0.28039, 0.35577, -5.3762),
    (450.0, 0.28863, 0.35714, -6.7262), (475.0, 0.29685, 0.35823, -8.5955),
    (500.0, 0.30505, 0.35907, -11.324), (525.0, 0.31320, 0.35968, -15.628),
    (550.0, 0.32129, 0.36011, -23.325), (575.0, 0.32931, 0.36038, -40.770),
    (600.0, 0.33724, 0.36051, -116.45),
]

# Lightroom's Tint slider is not a colorimetric unit — it's a scaled distance along the
# isotherm. This factor maps our (u,v) offset onto the -150..+150 slider Adobe exposes.
# Calibrated against the DNG SDK's own tint scale.
TINT_SCALE = 3000.0

TEMP_MIN, TEMP_MAX = 1667.0, 25000.0
TINT_MIN, TINT_MAX = -150.0, 150.0

# sRGB / Rec.709 primaries, used when a camera matrix isn't available. Far less accurate
# than the real sensor matrix, but it keeps the estimate in the right postcode instead of
# falling back to a constant.
_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)


def _xy_to_uv(x: float, y: float) -> Tuple[float, float]:
    """CIE 1931 xy -> CIE 1960 UCS uv, the space the Planckian locus is defined in."""
    d = -2.0 * x + 12.0 * y + 3.0
    if abs(d) < 1e-12:
        return 0.0, 0.0
    return 4.0 * x / d, 6.0 * y / d


def uv_to_temp_tint(u: float, v: float) -> Tuple[float, float]:
    """(u, v) -> (Kelvin, Lightroom tint). Robertson's method.

    Walk the isotherms until the sign of the distance flips: the light's chromaticity
    has just been crossed, so the true colour temperature lies between this isotherm and
    the last. Interpolate for the temperature; the residual distance ALONG the isotherm
    is the green/magenta tint.
    """
    last_dt = 0.0
    last_dv = 0.0
    last_du = 0.0

    for i in range(len(_ROBERTSON)):
        mk, ut, vt, slope = _ROBERTSON[i]
        du, dv = 1.0, slope
        # Normalise the isotherm direction so the distance below is a true distance.
        norm = math.hypot(du, dv)
        du, dv = du / norm, dv / norm
        # Signed distance from the light to this isotherm.
        dt = (v - vt) * du - (u - ut) * dv

        if i > 0 and dt <= 0.0 < last_dt:
            # Crossed between isotherm i-1 and i. Interpolate in reciprocal Kelvin, where
            # the locus is close to linear — that is the whole point of working in mireds.
            #
            # The fraction is how far the light sits FROM THE PREVIOUS isotherm, i.e.
            # last_dt / (last_dt + |dt|). Writing it the other way round — |dt| over the
            # same total, which is what this did — puts the temperature on the WRONG SIDE
            # of every isotherm. It read a 6500 K light as 5841 K and shifted the tint +9
            # magenta on every photo from every camera.
            span = last_dt - dt                      # dt <= 0 < last_dt, so span > 0
            frac = last_dt / span if span > 1e-12 else 0.0
            mk_prev = _ROBERTSON[i - 1][0]
            mired = mk_prev + frac * (mk - mk_prev)
            temp = 1.0e6 / mired if mired > 1e-9 else TEMP_MAX

            # Tint: how far off the locus the light sits, measured ALONG the isotherm it
            # landed on. Interpolate the isotherm direction too, or the tint gets a visible
            # kink at every table entry.
            du_i = last_du + frac * (du - last_du)
            dv_i = last_dv + frac * (dv - last_dv)
            norm_i = math.hypot(du_i, dv_i)
            if norm_i > 1e-12:
                du_i, dv_i = du_i / norm_i, dv_i / norm_i

            # Tint is the distance from the light to the LOCUS, measured ALONG the
            # isotherm — NOT perpendicular to it. Perpendicular is what the search above
            # just drove to zero to find the crossing, so measuring that way returns 0.0
            # for every photo ever taken (it did: 150/150 came back exactly +0.0).
            #
            # The locus point is the interpolated one between the two table entries; using
            # a table entry directly puts a visible step in the tint at every isotherm.
            u_loc = _ROBERTSON[i - 1][1] + frac * (ut - _ROBERTSON[i - 1][1])
            v_loc = _ROBERTSON[i - 1][2] + frac * (vt - _ROBERTSON[i - 1][2])
            offset = (u - u_loc) * du_i + (v - v_loc) * dv_i
            tint = -offset * TINT_SCALE

            return (float(np.clip(temp, TEMP_MIN, TEMP_MAX)),
                    float(np.clip(tint, TINT_MIN, TINT_MAX)))

        last_dt, last_du, last_dv = dt, du, dv

    # Off the end of the table: bluer than 25000 K or redder than 1667 K.
    return (TEMP_MIN if v > 0.3 else TEMP_MAX), 0.0


def tint_bias(presets: Sequence[Tuple[float, float]], temp: float) -> float:
    """How much tint OUR conversion invents at `temp`, for this specific camera.

    The DNG spec calibrates a camera with TWO colour matrices — one at tungsten, one at
    D65 — and interpolates between them by colour temperature. LibRaw hands us only the
    D65 one. So the conversion is exact at daylight and drifts as the light moves away
    from it, and the drift is camera-specific:

        Sony A7M4 presets, which are NEUTRAL by definition (tint 0):
            Tungsten 3033 K -> +8.2      Daylight 5537 K -> +18.5
            4500 K   4820 K -> +13.0     Shade    7848 K -> +21.5
        Canon R6, same test: -1.0 to -2.3   (no meaningful bias)

    Every RAW carries the fix inside it. The camera's WB PRESETS (Tungsten, Daylight,
    Cloudy, Shade) are neutral by design, so whatever tint we compute for them IS our
    error at that temperature. Measure it at each preset, interpolate in mireds — where
    the drift is close to linear — and subtract.

    `presets` is [(our_temp, our_tint), …] for the camera's own neutral presets.
    """
    pts = sorted((t, i) for t, i in presets if t and 1500.0 <= t <= 25000.0)
    if not pts:
        return 0.0
    if len(pts) == 1:
        return pts[0][1]

    mired = 1.0e6 / max(temp, 1.0)
    xs = [1.0e6 / t for t, _ in pts]          # mireds, ascending as temp descends
    ys = [i for _, i in pts]
    order = np.argsort(xs)
    xs = np.asarray(xs)[order]
    ys = np.asarray(ys)[order]
    # Clamped linear interpolation: never extrapolate a bias beyond the range the camera
    # actually gave us evidence for.
    return float(np.interp(mired, xs, ys))


# --------------------------------------------------------------------------- trustworthiness
# An as-shot neutral only tells us the light when the three channels actually DIFFER. Some
# files carry a neutral of ~(1, 1, 1): the white balance is already applied to the pixels, so
# there is no illuminant left to read. Measured over 1,729 Smart Previews across 28 catalogs:
# every file whose channel spread was below 1.35 produced 2,165-2,260 K with the tint pinned at
# -150, while the LOWEST spread among plausible readings was 1.426 — a clean gap. Affected
# bodies in this photographer's work: Sony ILCE-7M4 and ILCE-7RM5, and the Canon EOS-1D X
# (22-25 of every 40 photos in some shoots).
#
# A tint at Lightroom's own ±150 rail is the second signature: it is not a white balance anyone
# chose, it is what a conversion produces when it has run out of range.
MIN_NEUTRAL_SPREAD = 1.35
TINT_RAIL = 150.0
TINT_RAIL_EPS = 0.1


def neutral_has_illuminant(neutral) -> bool:
    """False when the file's neutral carries no light information (already white-balanced)."""
    try:
        vals = [abs(float(v)) for v in list(neutral)[:3]]
    except (TypeError, ValueError):
        return False
    if len(vals) < 3 or min(vals) <= 0:
        return False
    return (max(vals) / min(vals)) >= MIN_NEUTRAL_SPREAD


def temp_tint_trustworthy(temp, tint) -> bool:
    """False for a reading at the tint rail, or a temperature outside Lightroom's range."""
    if temp is None:
        return False
    try:
        temp = float(temp)
        tint = float(tint) if tint is not None else 0.0
    except (TypeError, ValueError):
        return False
    if not (2000.0 <= temp <= 50000.0):
        return False
    # `uv_to_temp_tint` returns TEMP_MIN / TEMP_MAX with tint 0.0 when the chromaticity falls
    # off the end of the Robertson table ("no solution", see its last line) — a sentinel, not a
    # reading. Measured: 33 of 126 Sony ILCE-7RM5 frames in one wedding came back as exactly
    # 25,000 K this way.
    if temp <= TEMP_MIN + 1.0 or temp >= TEMP_MAX - 1.0:
        return False
    return abs(tint) < TINT_RAIL - TINT_RAIL_EPS


def neutral_to_temp_tint(neutral_rgb: Sequence[float],
                         xyz_to_cam: Optional[np.ndarray] = None) -> Optional[Tuple[float, float]]:
    """The camera's as-shot (Temperature, Tint), from the neutral it was shot at.

    `neutral_rgb` is the camera-space RGB of a neutral subject (DNG "AsShotNeutral",
    i.e. the reciprocal of the WB multipliers). `xyz_to_cam` is the camera's 3x3
    XYZ->sensor matrix (rawpy's `rgb_xyz_matrix[:3]`); without it we fall back to sRGB
    primaries, which is rough but still per-photo.
    """
    n = np.asarray(neutral_rgb, dtype=np.float64).reshape(-1)[:3]
    if n.size < 3 or not np.all(np.isfinite(n)) or np.any(n <= 0):
        return None
    # THE ONE GATE every anchor path goes through (preview_decode.as_shot_temp_tint,
    # exif.dng_white_balance, exif.raw_white_balance, from_rggb_levels, the eyedropper).
    # A neutral whose channels are near-equal is not a reading: the pixels are already
    # white-balanced and the light is gone. Converting it produced ~2,200 K with the tint at
    # the rail, and a wedding of Sony frames was anchored there (604 of 700 on one body).
    # Guarding here rather than at each caller is deliberate — the Smart-Preview path was
    # missed when only two of the five callers were guarded.
    if not neutral_has_illuminant(n):
        return None

    try:
        if xyz_to_cam is not None:
            m = np.asarray(xyz_to_cam, dtype=np.float64)[:3, :3]
            if not np.all(np.isfinite(m)) or abs(np.linalg.det(m)) < 1e-12:
                return None
            # The neutral is in camera space; invert the matrix to get back to XYZ.
            xyz = np.linalg.solve(m, n)
        else:
            xyz = _SRGB_TO_XYZ @ n
    except np.linalg.LinAlgError:
        return None

    total = float(xyz.sum())
    if total <= 1e-12 or not np.isfinite(total):
        return None
    x, y = float(xyz[0]) / total, float(xyz[1]) / total
    u, v = _xy_to_uv(x, y)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    tt = uv_to_temp_tint(u, v)
    # A result sitting on Lightroom's own tint rail is what a conversion returns when it has
    # run out of range — not a white balance anyone shot. Unavailable beats a false number.
    if tt is not None and not temp_tint_trustworthy(tt[0], tt[1]):
        return None
    return tt


def from_rggb_levels(rggb: Sequence[float],
                     xyz_to_cam: Optional[np.ndarray] = None) -> Optional[Tuple[float, float]]:
    """(Temperature, Tint) from a camera's as-shot RGGB WB *levels*.

    The levels are multipliers (what the camera would scale each channel by), so the
    neutral — the colour a grey card actually landed on — is their reciprocal.
    """
    v = [float(x) for x in list(rggb)[:4] if x is not None]
    if len(v) < 3 or min(v[:3]) <= 0:
        return None
    r, g, b = v[0], v[1], (v[3] if len(v) >= 4 else v[2])
    if len(v) >= 4:
        g = (v[1] + v[2]) / 2.0        # average the two green photosites
        b = v[3]
    neutral = [g / r, 1.0, g / b]      # reciprocal multipliers, normalised on green
    return neutral_to_temp_tint(neutral, xyz_to_cam)

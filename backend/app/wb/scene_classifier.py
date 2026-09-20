"""Classify a frame into a lighting scene from EXIF + as-shot data — no ML, no new deps.

Pure heuristics over fields the R6 pipeline already extracts (as-shot Kelvin, ISO/shutter/
aperture, capture time, flash). The as-shot Kelvin is the PRIMARY signal — it is a direct
measurement of the light — and ISO/shutter/aperture (as an EV estimate) only disambiguate
indoor vs outdoor where Kelvin alone is unsure.

Returns (scene_key, confidence). Confidence is HIGH (up to 1.0) when the Kelvin decisively
names a category — clearly warm-indoor or clearly daylight — because those are exactly the
cases where a drifted model prediction is most obviously wrong and should be clamped firmly.
It falls BELOW 0.5 in the ambiguous 3800-5100 K zone, where the clamp should stay gentle.

All bands, the golden-hour window and the EV thresholds live in wb_scene_priors — this file
holds only the decision logic, no magic numbers.
"""
from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Optional

from .wb_scene_priors import (EV_INDOOR_MAX, EV_OUTDOOR_MIN, FALLBACK_CONFIDENCE,
                              FALLBACK_SCENE, GOLDEN_HOUR_END_H, GOLDEN_HOUR_START_H)

# NIGHT WARM GUARD (reversible; scoped to NIGHT EV only, so daylight — the measured WB benchmark —
# is never touched). A very DARK frame that reads COOL is almost always a warm artificial-light
# scene (string lights / sparklers / tungsten) whose bright point sources fooled the camera's
# auto-WB cool; faithfully rendering that cool reading turns a warm venue BLUE (the reported bug —
# a night sparkler reception rendered blue). When on, such a frame is reclassified to the warm
# tungsten band so the scene prior warms it. Revert instantly: CULLEDIT_WB_NIGHT_WARM=0. Tune the
# night cutoff / cool threshold via CULLEDIT_WB_NIGHT_EV / CULLEDIT_WB_NIGHT_COOL_K.
NIGHT_WARM = os.environ.get("CULLEDIT_WB_NIGHT_WARM", "1") not in ("0", "", "false", "False")
NIGHT_EV_MAX = float(os.environ.get("CULLEDIT_WB_NIGHT_EV", "5.5"))
NIGHT_COOL_K = float(os.environ.get("CULLEDIT_WB_NIGHT_COOL_K", "4350"))


def _as_shot_k(exif: dict) -> Optional[float]:
    """Camera as-shot colour temperature (Canon ColorTempAsShot and friends)."""
    for key in ("as_shot_temp_k", "ColorTempAsShot", "color_temp_as_shot", "as_shot_temp"):
        v = exif.get(key)
        if v is None:
            continue
        try:
            k = float(v)
        except (TypeError, ValueError):
            continue
        if 1500.0 <= k <= 12000.0:
            return k
    return None


def _shutter_seconds(v) -> Optional[float]:
    """Shutter as seconds from a float, an int, or a '1/250' / '0.004' string."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if v > 0 else None
    s = str(v).strip()
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            den = float(den)
            return float(num) / den if den else None
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def _f_number(v) -> Optional[float]:
    if v is None:
        return None
    try:
        s = str(v).lower().replace("f/", "").replace("f", "").strip()
        n = float(s)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def _ev(exif: dict) -> Optional[float]:
    """Scene light level EV = log2(N^2 / t) - log2(ISO/100). Higher = brighter (outdoor)."""
    n = _f_number(exif.get("aperture"))
    t = _shutter_seconds(exif.get("shutter"))
    try:
        iso = float(exif.get("iso")) if exif.get("iso") is not None else None
    except (TypeError, ValueError):
        iso = None
    if not n or not t or not iso or iso <= 0:
        return None
    try:
        return math.log2((n * n) / t) - math.log2(iso / 100.0)
    except (ValueError, ZeroDivisionError):
        return None


def _local_hour(exif: dict) -> Optional[float]:
    """Capture hour as a float (17.5 = 17:30) from an ISO datetime string or epoch."""
    ct = exif.get("capture_time") or exif.get("DateTimeOriginal")
    if ct:
        s = str(ct).replace("T", " ").strip()
        # Lightroom/EXIF often uses 'YYYY:MM:DD HH:MM:SS'; normalise the date separators.
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                dt = datetime.strptime(s[:19], fmt)
                return dt.hour + dt.minute / 60.0
            except ValueError:
                continue
    ep = exif.get("capture_epoch")
    try:
        if ep is not None:
            dt = datetime.fromtimestamp(float(ep))
            return dt.hour + dt.minute / 60.0
    except (TypeError, ValueError, OSError):
        pass
    return None


def _flash_fired(exif: dict) -> bool:
    """True when the frame's own EXIF says the flash actually fired."""
    v = exif.get("flash") if "flash" in exif else exif.get("Flash")
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v) & 0x1)      # EXIF Flash bit 0 = fired
    s = str(v).lower()
    return "fired" in s or ("on" in s and "off" not in s) or "did fire" in s


def classify_scene(exif: dict) -> tuple[str, float]:
    """(scene_key, confidence) for a frame, from its EXIF. See module docstring."""
    # 1) Flash wins outright — its own light dominates the exposure. (Beats tungsten etc.)
    #
    # `flash_dominant` is deliberately returned for EVERY flash-fired frame here,
    # indoor or outdoor — this single function also feeds resolver.py's EXPOSURE logic
    # (EV normalization reference, backlit detection, exposure model weighting), which
    # must not change as part of a white-balance fix. The indoor-vs-outdoor-flash WB
    # distinction (see wb_scene_prior_key_for_flash below) is applied ONLY at the
    # white-balance prior lookup call site, never here.
    if _flash_fired(exif):
        return ("flash_dominant", 0.90)

    k = _as_shot_k(exif)
    if k is None:
        return (FALLBACK_SCENE, FALLBACK_CONFIDENCE)

    ev = _ev(exif)
    hour = _local_hour(exif)
    indoor = ev is not None and ev <= EV_INDOOR_MAX
    outdoor = ev is not None and ev >= EV_OUTDOOR_MIN

    # 2) Golden hour: a warm-daylight frame captured near sunset. Time-gated so ordinary
    #    warm indoor light is not mistaken for it.
    if (hour is not None and GOLDEN_HOUR_START_H <= hour <= GOLDEN_HOUR_END_H
            and 4600.0 <= k <= 5400.0 and not indoor):
        return ("golden_hour", 0.72)

    # 2b) NIGHT WARM GUARD — a very dark frame reading cool is a warm scene fooled by bright
    #     light sources (sparklers/string lights). Warm it to the tungsten band instead of
    #     rendering the warm venue blue. Scoped to night EV; reversible (see the constant).
    if NIGHT_WARM and ev is not None and ev <= NIGHT_EV_MAX and k >= NIGHT_COOL_K:
        return ("tungsten_indoor", 0.7)

    # 2c) WARM INDOOR GUARD — camera AWB neutralizes tungsten light to ~5100K.
    #     For dark indoor (low EV) with neutral-ish Kelvin (4900-6200K), classify as tungsten.
    #     This catches tungsten/warm LED venues that the camera's AWB neutralized.
    if indoor and ev is not None and ev <= 7.5 and 4900.0 <= k <= 6200.0:
        # Low EV + neutral Kelvin = tungsten/warm indoor that AWB neutralized
        return ("tungsten_indoor", 0.7)

    # 3) Kelvin categories. HIGH confidence where the category is decisive; LOW in the
    #    ambiguous mixed zone. EV only nudges the indoor/outdoor split.
    if k < 2500.0:
        return ("sodium_vapor_night", 0.60)      # very warm + possibly green; uncertain
    if k < 2750.0:
        return ("candle_diya", 0.80)
    if k < 3100.0:
        # String fairy lights typically 2000-3000K. Below 2750K caught above.
        return ("string_fairy_lights", 0.75)
    if k < 3500.0:
        # Tungsten/incandescent indoor lighting typically 2700-3500K.
        return ("tungsten_indoor", 1.00)         # decisively warm indoor
    if k < 3800.0:
        # Warm white LED / CFL that mimics tungsten
        return ("tungsten_indoor", 0.95)         # warm indoor, slightly less certain
    if k < 4350.0:
        # Fluorescent (strong green) vs a mixed window+tungsten room — EXIF can't tell them
        # apart, so this is the genuinely ambiguous warm-neutral zone.
        return ("fluorescent", 0.50) if indoor else ("mixed_window_tungsten", 0.45)
    if k < 4350.0:
        return ("cool_led_venue", 0.60)          # cool artificial venue light
    if k < 5100.0:
        return ("window_indoor", 0.50) if indoor else ("cool_led_venue", 0.50)
    if k < 6200.0:
        # Daylight zone. Indoor-EV at this Kelvin means window light; otherwise open sky.
        # But for DARK indoor (low EV), a neutral reading is likely tungsten neutralized by AWB.
        if indoor and ev is not None and ev <= 7.5:
            return ("tungsten_indoor", 0.7)
        return ("window_indoor", 0.85) if indoor else ("daylight_direct", 1.00)
    if k < 6600.0:
        return ("overcast", 0.85)
    if k < 7200.0:
        return ("overcast", 0.75) if not outdoor else ("open_shade", 0.70)
    return ("open_shade", 0.80)


def wb_prior_scene_for(scene_key: str, confidence: float, exif: dict) -> tuple[str, float]:
    """Remap `flash_dominant` to an outdoor scene, for the WHITE-BALANCE prior lookup ONLY.

    `classify_scene` deliberately returns `flash_dominant` for every flash-fired frame,
    indoor or outdoor alike, because it also feeds resolver.py's EXPOSURE logic (EV
    normalization reference, backlit detection, exposure model weighting) which must not
    change here. But `flash_dominant`'s WB band is the close-up INDOOR flash one (3400-
    4200 K) — pulling an outdoor fill-flash frame (bright daylight, flash only filling
    shadow) toward that warm indoor band would be exactly the "every flash photo becomes
    indoor" mistake, the mirror of the old "every flash photo becomes daylight" one this
    band was changed away from.

    Call this ONLY at the white-balance prior lookup (resolver.py, right before
    apply_scene_prior) — never at an exposure call site. EV_OUTDOOR_MIN is the same
    decisive-outdoor bar `classify_scene` already uses for non-flash frames, so an
    outdoor-flash frame gets the identical threshold, not a separately invented one.
    """
    if scene_key != "flash_dominant":
        return scene_key, confidence
    ev = _ev(exif)
    if ev is not None and ev >= EV_OUTDOOR_MIN:
        return ("daylight_direct", 0.85)
    return scene_key, confidence

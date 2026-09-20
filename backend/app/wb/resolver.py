"""Tiered WB resolution + Layer-3 blend + cluster-median smoothing (Module 4).

Per frame:
  1. Style model predicts a DELTA-from-as-shot (temp, tint) + exposure + confidence.
  2. Tier assignment from confidence + metadata availability:
        EXACT     : high-confidence prediction with an as-shot anchor
        STRONG    : moderate-confidence prediction
        ESTIMATE  : low-confidence prediction
        POOL_ANCHOR: no usable prediction -> fall back to the cluster/pool anchor
  3. Layer 3 (REQUIRED) measures a pixel-based correction and is BLENDED in with
     confidence weighting (less trust in the model -> more weight to Layer 3),
     after clamping the Layer-3 delta.
  4. Total per-frame delta is clamped, then resolved = as_shot + delta.

Second pass: cluster-median smoothing per lighting session.

Debug fields are written AFTER the last mutation (post-smoothing), so they always
reflect the FINAL resolved values — no stale echoes.
"""
from __future__ import annotations

import collections
import logging
import os
import statistics
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..config import SETTINGS, WBConfig
from ..ingest.job_model import Frame, Job, JobState
from ..tone import TONE_KEYS, auto_tone, CLIP_HIGH, CLIP_LOW
from editor.technical_correction.shadow_black_predictor import ShadowBlackPredictor, ShadowBlackConfig, analyze_shadow_black
from editor.technical_correction.raw_analysis import RawAnalysisResult, LuminanceStats
from editor.technical_correction.semantic_masks import SemanticMasks
from ..training.develop_params import TARGET_NAMES
from ..training.camera import CameraMetadata
from ..training.predict import StylePredictor, StylePrediction
from . import layer3
from . import final_validator
from .prior_clamp import apply_scene_prior
from .wb_scene_priors import SKIN_COOL_OUTDOOR as _SKIN_COOL
from .wb_scene_priors import (prior_applies, EV_INDOOR_MAX, EV_OUTDOOR_MIN,
                              INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K,
                              OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K)
from .scene_classifier import classify_scene, wb_prior_scene_for, _ev as _scene_ev, \
    _flash_fired as _scene_flash_fired
from ..edit_settings import get as _es_get


def _frame_exif(f: Frame) -> dict:
    """EXIF for the scene classifier, from fields the pipeline already extracted."""
    return {
        "as_shot_temp_k": (f.wb.color_temp_as_shot
                           if f.wb.color_temp_as_shot is not None else f.wb.temp_from_raw),
        "iso": f.iso, "shutter": f.shutter, "aperture": f.aperture,
        "capture_time": f.capture_time, "capture_epoch": getattr(f, "capture_epoch", None),
        "flash": getattr(f, "flash", None),
    }


def _camera_ev(f: Frame) -> Optional[float]:
    """Compute camera EV (Exposure Value) from aperture, shutter speed, and ISO.
    
    EV = log2(aperture^2 / shutter_speed) + log2(ISO / 100)
    
    This is the ACTUAL exposure the camera used, independent of scene brightness.
    A photo at f/2.8, 1/200s, ISO 800 has EV = log2(2.8^2 / 0.005) + log2(800/100) ≈ 8.8 + 3 = 11.8
    
    Returns None if any required metadata is missing.
    """
    aperture = f.aperture
    shutter = f.shutter
    iso = f.iso
    
    # Convert string values to float (e.g., "1/200" -> 0.005)
    def _to_float(v):
        if v is None:
            return None
        try:
            if isinstance(v, str) and "/" in v:
                # Parse fractional shutter like "1/200"
                parts = v.split("/")
                if len(parts) == 2:
                    return float(parts[0]) / float(parts[1])
            return float(v)
        except (ValueError, ZeroDivisionError):
            return None
    
    aperture = _to_float(aperture)
    shutter = _to_float(shutter)
    iso = _to_float(iso)
    
    if not (aperture and aperture > 0 and shutter and shutter > 0 and iso and iso > 0):
        return None
    
    try:
        # aperture is f-number (e.g., 2.8), shutter is in seconds (e.g., 0.005 for 1/200)
        # EV100 = log2(aperture^2 / shutter)
        ev100 = np.log2((aperture * aperture) / shutter)
        # Adjust for ISO: EV = EV100 + log2(ISO / 100)
        ev = ev100 + np.log2(iso / 100.0)
        return float(ev)
    except (ValueError, ZeroDivisionError):
        return None


def _ev_normalized_exposure(f: Frame, base_exposure: float, scene_key: str = None) -> float:
    """Normalize exposure prediction using camera EV with scene-specific reference.

    The idea: if two photos have the same scene brightness but different camera settings,
    their EV will differ. We normalize to a scene-specific reference EV.

    This prevents over-brightening a photo that was already correctly exposed for its EV,
    or over-darkening one that was correctly exposed but used higher ISO.

    GATING: Only applies when ALL of aperture, shutter, ISO are present and valid.
    If any is missing, returns base_exposure unchanged (no adjustment).
    """
    # GATE 1: Check EV normalization is enabled
    if os.environ.get("CULLEDIT_EV_NORMALIZE", "1") in ("0", "false", "off", "no"):
        return base_exposure

    # GATE 2: Get camera EV - validates aperture, shutter, ISO all present
    cam_ev = _camera_ev(f)
    if cam_ev is None:
        # Missing camera metadata - CANNOT normalize, return unchanged
        log.debug("EV normalize skipped for %s: missing aperture/shutter/ISO", f.basename)
        return base_exposure

    # GATE 3: Validate EV is in plausible range (EV 0-20)
    if not (0 <= cam_ev <= 20):
        log.debug("EV normalize skipped for %s: EV %.2f out of range", f.basename, cam_ev)
        return base_exposure

    # Only apply EV normalization when BRIGHTENING (base_exposure > 0).
    # If we're darkening (base_exposure < 0), the image is overexposed and we should
    # trust the histogram. EV normalization would incorrectly fight the correction.
    if base_exposure <= 0:
        log.debug("EV normalize skipped for %s: base_exposure %.2f <= 0 (darkening)", f.basename, base_exposure)
        return base_exposure

    # EV normalization ONLY for truly outdoor scenes where camera EV = scene brightness.
    # For indoor/window/shade/flash: camera EV = ISO/aperture for the LIGHT LEVEL, not brightness.
    # High ISO indoors = dark room, not bright scene. Don't normalize these.
    ev_norm_scenes = {"daylight_direct", "daylight_overcast", "flash_dominant"}
    if scene_key not in ev_norm_scenes:
        log.debug("EV normalize skipped for %s: scene (%s) - camera EV reflects ISO not brightness", f.basename, scene_key)
        return base_exposure

    # Scene-specific reference EV for outdoor scenes only
    SCENE_REF_EV = {
        "daylight_direct": 14.0,      # Sunny: ISO 100, f/8-11, 1/500+
        "daylight_overcast": 12.5,    # Cloudy: ISO 200-400, f/4-5.6
        "flash_dominant": 10.0,       # Flash: ISO 100-400, f/4-8
    }
    
    REF_EV = SCENE_REF_EV.get(scene_key, 10.0)
    
    # How many stops off from the scene's normal reference?
    ev_diff = cam_ev - REF_EV

    # Only compensate if EV is significantly different from reference
    # (within ±1 stop of reference = no compensation)
    if abs(ev_diff) < 1.0:
        log.debug("EV normalize: %s cam_ev=%.2f (diff=%.2f) within ±1 stop of scene REF_EV=%.1f, no compensation",
                  f.basename, cam_ev, ev_diff, REF_EV)
        return base_exposure

    # If camera EV is higher than reference, the photo used more exposure than typical
    # for this scene (e.g., wider aperture, slower shutter, higher ISO) → reduce compensation
    # Each stop of EV difference = 0.25 stop of exposure compensation (conservative)
    max_compensation = float(os.environ.get("CULLEDIT_MAX_EV_COMP", "1.0"))
    compensation = np.clip(ev_diff * 0.25, -max_compensation, max_compensation)

    adjusted = base_exposure - compensation

    log.debug("EV normalize: %s scene=%s cam_ev=%.2f ref_ev=%.1f diff=%.2f comp=%.2f base=%.2f -> %.2f",
              f.basename, scene_key, cam_ev, REF_EV, ev_diff, compensation, base_exposure, adjusted)

    return adjusted

log = logging.getLogger("cullandedit.resolver")

TIER_EXACT = "EXACT"
TIER_STRONG = "STRONG"
TIER_ESTIMATE = "ESTIMATE"
TIER_POOL = "POOL_ANCHOR"

# How much the learned model and the gray-world layer are allowed to move WB away from
# the camera's own reading.
#
# HISTORY, because the swing matters: with the OLD 42k model these were both 0, and that
# was correct — measured held-out, anchor alone beat anchor+model (189 K vs 274 K). Every
# correction made WB worse than simply reading the camera. That model had barely learned
# temperature.
#
# The 62,225-photo model is a different animal (temp_delta |w| 831 -> 13,962; highlights,
# shadows and whites went from DEAD to learned). Re-measured on 600 held-out photos from a
# catalog it never saw, the model now BEATS the camera on temperature by 25% — so the
# temperature weight is on. Gray-world (LAYER3) stays 0: it was never the thing that
# helped, and nothing has changed about it.
# TEMPERATURE and TINT need DIFFERENT weights, and one shared MODEL_WEIGHT is why this
# had to sit at 0. Measured on 600 held-out photos from a catalog the 62,225-photo model
# never saw, against the photographer's own choices (baseline = keep the camera's as-shot,
# i.e. weight 0 — what shipped):
#
#     TEMPERATURE   w=0: 831 K   w=0.5: 691 K   w=1.0: 617 K   <- optimal 1.00 (+25.7%)
#     TINT          w=0: 4.39    w=0.5: 4.56    w=1.0: 5.07    <- optimal 0.05 (+0.2%)
#
# The model has genuinely learned this photographer's temperature and is worse than the
# camera at tint. With one knob, the tint damage cancelled the temperature win and 0 was
# the right call; with two, temperature gets the full benefit and tint keeps the anchor.
# RE-MEASURE BOTH after any retrain — these are properties of the trained model, not
# constants. (tools: see the held-out sweep in the session that set them.)
#
# ── 2026-07-18: TINT WEIGHT RAISED 0 -> 0.8 after the CAMERA-AWARE rebuild. ──
# The camera-blind numbers above were the model's limit; camera-awareness changed tint.
# Re-measured leave-one-catalog-out (train kishor 1+2, held-out kishor 3 n=2500,
# tools/measure_wb_loso.py), baseline = camera as-shot (weight 0):
#     TEMPERATURE   as-shot 842 K   camera-aware 385 K   optimal w≈0.96  (keep 1.0)
#     TINT          as-shot 6.57    camera-aware 3.80    optimal w≈0.82  -> 3.65
# The OLD model's tint HURT (w=0 best); the rebuilt model's tint HELPS. These catalogs store
# no as-shot WB (0/4000), so the model learned tint as an ABSOLUTE (delta from NEUTRAL 0) —
# on the offline/catalog path the tint anchor falls back consistently, so a high weight
# applies the model's learned tint rather than double-counting. CAVEAT: if the RAW tint
# anchor (tint_from_raw) is ever populated AND good, re-measure against THAT baseline, not
# as-shot. Env-reversible if it regresses.
MODEL_TEMP_WEIGHT = float(os.environ.get("CULLEDIT_WB_MODEL_TEMP_WEIGHT", "1.0"))
MODEL_TINT_WEIGHT = float(os.environ.get("CULLEDIT_WB_MODEL_TINT_WEIGHT", "1.0"))
# Back-compat: the old single knob still overrides BOTH when set explicitly.
_LEGACY = os.environ.get("CULLEDIT_WB_MODEL_WEIGHT")
if _LEGACY is not None:
    MODEL_TEMP_WEIGHT = MODEL_TINT_WEIGHT = float(_LEGACY)
MODEL_WEIGHT = MODEL_TEMP_WEIGHT          # kept for callers/tests that read it
# Layer 3 (per-photo pixel analysis: skin-tone + gray-world) — OFF by default so classical
# CV does not re-adjust WB photo-by-photo. The trained model (as-shot anchor + learned
# delta) is the authority for temperature/tint; Layer 3 is per-photo and was the source of
# photo-to-photo inconsistency across cameras. Re-enable with CULLEDIT_WB_LAYER3_WEIGHT=1.
# 0.75, applied PER SCENE (see resolve_job): measured best on 560 of the photographer's own
# edits — 398 K error with no skin correction, 379 K with this. Set 0 to disable entirely.
LAYER3_WEIGHT = float(os.environ.get("CULLEDIT_WB_LAYER3_WEIGHT", "0.75"))
# How far one photo may deviate from its scene's correction, and what counts as evidence that
# it should: its own prediction must disagree by more than this many times the scene's own
# spread (median absolute deviation), and by at least PER_PHOTO_MIN_K, and the frame must
# carry a skin measurement. The deviation is then capped — a nudge, never a jump.
PER_PHOTO_MAX_K = float(os.environ.get("CULLEDIT_WB_PER_PHOTO_MAX_K", "150"))
PER_PHOTO_MIN_K = float(os.environ.get("CULLEDIT_WB_PER_PHOTO_MIN_K", "200"))
PER_PHOTO_EVIDENCE_MAD = float(os.environ.get("CULLEDIT_WB_PER_PHOTO_MAD", "3.0"))

# Indoor anti-blue guard: cooling below the camera's reading drains the warm ambience of
# an indoor venue and renders it blue. This existed to contain a correction stack that
# was pulling against a BAD anchor; with the anchor read properly from the RAW there is
# nothing to contain, so it only bites if the dials above are turned back up.
COOL_DAMP = float(os.environ.get("CULLEDIT_WB_COOL_DAMP", "1.0"))
MAX_COOL_K = float(os.environ.get("CULLEDIT_WB_MAX_COOL_K", "50000"))
# The green<->magenta anti-cast cap. Raised 10 -> 50 (2026-07-19) at the photographer's
# request ("don't set a limit on tint") — a per-photo tint should not be clipped below their
# real -20..+43 range. Still bounded so a single wild prediction can't invert the cast.
MAX_TINT_SHIFT = float(os.environ.get("CULLEDIT_WB_MAX_TINT", "50"))

# --- GLOBAL WARMTH PREFERENCE (creamy soft yellow look) ---------------------------
# Adds a consistent warmth offset to ALL photos (indoor + outdoor) regardless of scene.
# This is the photographer's stylistic choice: "I want everything slightly warm/creamy."
# Positive = warmer (more yellow/amber), Negative = cooler (more blue).
# Typical "creamy soft yellow" = +100 to +300 K. Default 0 = no forced warmth.
GLOBAL_WARMTH_K = float(os.environ.get("CULLEDIT_WB_GLOBAL_WARMTH_K", "0"))
# Optional: also add a slight magenta tint for that "film-like" creamy look
# Positive = magenta, Negative = green. Typical creamy = +2 to +5.
GLOBAL_TINT = float(os.environ.get("CULLEDIT_WB_GLOBAL_TINT", "0"))

# --- OUTDOOR-ONLY warmth nudge (photographer's request: "a little bit of warmth in
# outdoor") ---------------------------------------------------------------------
# Unlike GLOBAL_WARMTH_K above, this applies ONLY to frames classify_scene puts in an
# outdoor scene (daylight_direct, golden_hour, overcast, open_shade — the same set the
# 4700-5800 K band already covers, plus an outdoor fill-flash frame, which is remapped
# to daylight_direct for WB purposes — see wb_prior_scene_for). Indoor/flash-indoor
# scenes are completely unaffected. Applied in pass 2b, AFTER the scene-prior clamp and
# cluster smoothing — same stage GLOBAL_WARMTH_K/legacy warmth already use for a taste
# nudge — so it can push a frame a little past the nominal band edge on purpose, the
# same way a photographer's own warmth slider does; it does not widen the band itself.
# Default is deliberately SMALL ("a little bit", not a re-grade): +120 K reads as a
# gentle warm shift, not a color cast. Reversible: CULLEDIT_WB_OUTDOOR_WARMTH_K=0.
OUTDOOR_WARMTH_K = float(os.environ.get("CULLEDIT_WB_OUTDOOR_WARMTH_K", "120"))
OUTDOOR_WARMTH_SCENES = frozenset({"daylight_direct", "golden_hour", "overcast", "open_shade"})

# --- CONSISTENT WB WARMTH ACROSS ALL CAMERAS ---------------------------------------
# Adds a consistent warmth offset to ALL photos (indoor + outdoor) regardless of camera.
# This ensures every camera body renders with the same "soft warm" look.
# Applied AFTER per-photo neutral correction (cluster anchor), so camera-specific
# variations are minimized and the photographer's stylistic choice is uniform.
# Typical "soft warm" = +100 to +300 K. Default 150 = subtle creamy warmth.
CONSISTENT_WB_WARMTH_K = float(os.environ.get("CULLEDIT_WB_CONSISTENT_WARMTH_K", "150"))

# --- CONSISTENT EXPOSURE ACROSS GALLERY --------------------------------------------
# Gallery-wide exposure bias applied AFTER per-photo learned/auto exposure.
# This gives a consistent "brightness feel" across the whole gallery while still
# allowing per-photo adaptation to scene lighting. Typical: +0.1 EV for slightly
# lifted gallery look. Default 0.1 EV.
CONSISTENT_EXPO_BIAS_EV = float(os.environ.get("CULLEDIT_EXPO_CONSISTENT_BIAS_EV", "0.1"))

# --- CONSISTENCY MODE --------------------------------------------------------------
# When ON (1.0), forces stronger alignment to gallery-wide targets by reducing
# per-photo variation and increasing cross-camera/scene uniformity.
# 0.0 = pure per-photo adaptation (old behavior), 1.0 = maximum consistency.
CONSISTENCY_MODE = float(os.environ.get("CULLEDIT_CONSISTENCY_MODE", "1.0"))

# --- CONFIDENCE-AWARE FALLBACK + EXTREME-DELTA CLAMP -------------------------------
# Applied in the FINAL WB resolution only (no change to model/features/training/export).
# A low-confidence prediction is pulled back toward the RAW/camera neutral instead of
# overwriting it, and an extreme model delta is bounded before it is ever applied.
#
#   confidence < CONF_HARD  -> ignore the model, use the RAW neutral outright
#   confidence < CONF_SOFT  -> blend: final = neutral*(1-a) + predicted*a, a = confidence
#   otherwise               -> full (clamped) delta
#
# With MODEL_TEMP_WEIGHT=1 and LAYER3_WEIGHT=0 this reproduces the spec's formula exactly
# (resolved = anchor + factor*clamped_delta); the constants stay env-tunable.
def _max_model_delta_k() -> float:
    return float(os.environ.get("CULLEDIT_WB_MAX_MODEL_DELTA_K", "500"))

CONF_HARD = float(os.environ.get("CULLEDIT_WB_CONF_HARD", "0.10"))
CONF_SOFT = float(os.environ.get("CULLEDIT_WB_CONF_SOFT", "0.20"))
# DEFAULT OFF — and this is a MEASURED decision, not caution. `pred.confidence` is
# `1/(1+mean variance over all 53 targets)`, which is ~0.001 for EVERY frame (measured:
# min 0.0000, median 0.0010, max 0.0020 over 150 real frames). It is not a calibrated 0..1
# probability, so the spec's 0.10/0.20 thresholds trip on ~100% of frames and would disable
# the WB model outright, reverting every photo to the raw neutral (measured: final 4207 ->
# 4418 K on the test scene, AWAY from the photographer's target). The mechanism is correct;
# its input is not calibrated yet. So it ships behind this flag — enable it once confidence
# is recalibrated (per-axis, or via the fitted wb_confidence.json). Backward compatible by
# default, exactly as the spec also requires.
CONF_FALLBACK_ON = os.environ.get("CULLEDIT_WB_CONF_FALLBACK", "0") not in ("0", "", "false", "False")


def _confidence_fallback(model_temp_delta: float, confidence: float):
    """Confidence-aware fallback + ±MAX_MODEL_DELTA_K clamp for one frame's model delta.

    Returns (effective_temp_delta, factor, fallback_used, reason). `factor` is the same
    confidence weight to apply to the tint delta, so a distrusted prediction is pulled off
    BOTH axes, not just temperature. The temperature delta is clamped to ±MAX_MODEL_DELTA_K
    FIRST, so an extreme prediction can never be applied even at full confidence.
    """
    clamped = _clamp(float(model_temp_delta), -_max_model_delta_k(), _max_model_delta_k())
    c = float(confidence)
    if c < CONF_HARD:
        return (0.0, 0.0, True,
                f"confidence {c:.3f} < {CONF_HARD:.2f} — using RAW neutral, model delta skipped")
    if c < CONF_SOFT:
        a = _clamp(c, 0.0, 1.0)
        return (clamped * a, a, True,
                f"low confidence {c:.3f} < {CONF_SOFT:.2f} — blended toward RAW neutral (alpha={a:.2f})")
    return (clamped, 1.0, False, None)


# --- ADAPTIVE TINT (opt-in; default OFF = scene-consistent) ------------------------
# Wedding galleries want ONE tint per scene, so the default holds every frame in a lighting
# cluster to the cluster-median tint. Adaptive mode lets a frame keep its OWN measured tint
# WHEN there is clear evidence it genuinely differs (flash, LED stage, mixed light, sunset
# transition) — measured as a robust z-score of its neutral vs the cluster's own spread —
# and bounds how far it may drift so one noisy reading (a big red lehenga skewing the AWB)
# can never break gallery consistency.
ADAPTIVE_TINT = os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT", "0") == "1"
# PER-PHOTO TINT (default ON). Each frame keeps its OWN measured neutral tint instead of the
# cluster median. MEASURED, eternal wedding: tint_from_raw varies std 7 (range -3..29) and the
# photographer's own chosen tint varies just as much (std 7) — so anchoring every frame to one
# cluster-median tint collapsed it to a constant ("tint stuck at 15"). Temperature keeps its
# cluster anchor because the model's per-frame temp delta already gives it variation; tint has
# no such delta, so the median was all that survived. This restores the real per-photo signal.
PER_PHOTO_TINT = os.environ.get("CULLEDIT_WB_PER_PHOTO_TINT", "1") == "1"
# A deviation smaller than this (Lightroom tint units) is treated as noise -> hold the median.
ADAPTIVE_TINT_EVIDENCE_MIN = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT_MIN", "3"))
# How many robust-spreads (MADs) a frame must stand out from its cluster to count as evidence.
ADAPTIVE_TINT_Z = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT_Z", "1.5"))
ADAPTIVE_TINT_Z_HIGH = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT_ZHI", "3.0"))
# Bounded deviation from the cluster median: normal / very-high confidence.
ADAPTIVE_TINT_DEV = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT_DEV", "8"))
ADAPTIVE_TINT_DEV_HIGH = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TINT_DEVHI", "18"))
ADAPTIVE_TINT_MIN_SPREAD = 2.0   # floor on the cluster spread so a tight cluster isn't hair-trigger
# GATE 2 — the frame's measured TEMPERATURE must ALSO have shifted, i.e. the LIGHT genuinely
# changed. This is what separates a real lighting change (flash, LED stage, sunset, indoor->
# outdoor, tungsten) from a subject-colour cast (white dress, gold, skin, flowers, noise): a
# light change moves colour TEMPERATURE too; a coloured object mostly skews tint alone. A
# frame deviates ONLY when its tint AND its temperature both stand out from the cluster.
ADAPTIVE_TEMP_Z = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TEMP_Z", "1.5"))
ADAPTIVE_TEMP_MIN_K = float(os.environ.get("CULLEDIT_WB_ADAPTIVE_TEMP_MIN_K", "350"))
ADAPTIVE_TEMP_MIN_SPREAD_K = 150.0


def _lighting_changed(temp: float, temp_median: float, temp_spread: float) -> bool:
    """True when the frame's colour TEMPERATURE genuinely departs from its cluster — the
    signature of a real light change, not a coloured subject. Needs both an absolute shift
    (>= ADAPTIVE_TEMP_MIN_K) and a robust-z outlier, so a tight daylight run doesn't fire on
    a small wobble."""
    d = abs(temp - temp_median)
    if d < ADAPTIVE_TEMP_MIN_K:
        return False
    return d / max(temp_spread, ADAPTIVE_TEMP_MIN_SPREAD_K) >= ADAPTIVE_TEMP_Z


def _adaptive_tint(per_photo: float, median: float, spread: float,
                   lighting_changed: bool) -> float:
    """The tint a frame keeps under adaptive mode: the cluster median for consistency, UNLESS
    BOTH (1) its own measured neutral clearly/confidently disagrees with the cluster AND
    (2) the LIGHT actually changed (`lighting_changed`). Without the second gate, a strong
    tint outlier is treated as a subject-colour cast and held to the median. `spread` is the
    cluster's robust tint spread (MAD)."""
    if not lighting_changed:
        return median                                  # no real light change -> stay consistent
    dev = per_photo - median
    if abs(dev) < ADAPTIVE_TINT_EVIDENCE_MIN:
        return median                                  # within noise -> stay consistent
    z = abs(dev) / max(spread, ADAPTIVE_TINT_MIN_SPREAD)
    if z < ADAPTIVE_TINT_Z:
        return median                                  # not a clear outlier -> stay consistent
    cap = ADAPTIVE_TINT_DEV if z < ADAPTIVE_TINT_Z_HIGH else ADAPTIVE_TINT_DEV_HIGH
    return median + max(-cap, min(cap, dev))           # bounded genuine deviation

# Global taste dial, in Kelvin, applied to every resolved temperature.
# Negative = cooler/less warm, positive = warmer. 0 = neutral (measured light).
#
# This is a TASTE lever, not an accuracy fix, and the distinction matters. Measured
# against the photographer's own edits, our WB has NO consistent blue bias — on one shoot
# they grade 76 K warmer than us, on another 191 K cooler. So "always warm it up" would
# fix one shoot and wreck the other. This exists only for a photographer who genuinely
# prefers everything a fixed amount warmer than neutral; the honest per-photo answer is to
# retrain on their edits. Overridable per run via options["wb_warmth"] (Kelvin).
WB_BIAS_K = float(os.environ.get("CULLEDIT_WB_BIAS_K", "0"))
# Per-run warmth: a UI slider (-100..+100) mapped to Kelvin, applied on top of the global
# bias. Legacy single slider (wb_warmth + wb_scene) mapped to indoor vs outdoor, so the
# photographer can cool WARM/indoor scenes hard on a specific shoot WITHOUT touching daylight
# or their global calibration. Range raised 600 -> 1500 (2026-07): MEASURED, the photographer
# grades typical warm scenes to ~4315 K but cooled the mehendi shoot to ~2900 K — a ~1400 K
# extreme, per-shoot creative choice. A global cool wrecked their normal warm scenes (warm
# error 266 -> 1584 K), so the honest tool is a per-run cool that reaches far enough for that
# look when THEY choose it. -100 now cools an indoor scene by 1500 K.
WB_WARMTH_MAX_K = float(os.environ.get("CULLEDIT_WB_WARMTH_MAX_K", "1500"))


# How much the trained model's exposure counts vs the content-aware auto value. Low,
# because the shipped model's exposure is a near-constant ~+0.05 — auto must drive.
# How much the TRAINED exposure comes through, vs the content-aware histogram estimate.
#
# Was 0.15, because the previously shipped model's exposure was a near-constant (+0.05,
# stdev 0.06) — it had barely learned the target, so the histogram had to lead. The 2026-07
# retrain fixed that: the model's held-out exposure now has median +0.95 / stdev 0.73
# against the photographer's +0.86 / 0.82.
#
# MEASURED (tools/measure_exposure.py, held out on kishor 3, n=2500), median |err| EV:
#     W=0.00 (auto only)     0.514      W=0.70   0.273
#     W=0.15 (old default)   0.461      W=0.85   0.254
#     W=0.50                 0.321      W=1.00   0.248  <- optimum
# The old default was handing 85% of the weight to the WORSE estimator: auto alone is
# 0.514 EV and biased -0.46 (72.9% of frames too dark), while the model alone is 0.246.
#
# 0.90 rather than the 1.00 optimum: the curve is flat above 0.85 (0.250 vs 0.248, well
# inside noise), and keeping a tenth of the content-aware term leaves some signal for a
# frame unlike anything in training, where a purely learned value has nothing to check it.
EXPOSURE_MODEL_WEIGHT = float(os.environ.get("CULLEDIT_EXPOSURE_MODEL_WEIGHT", "0.9"))

# --- LEARNED-EXPOSURE CALIBRATION ------------------------------------------------------
# A ridge model regresses toward its own mean, so its exposure comes out both too dark and
# too flat. MEASURED against the photographer's own Exposure2012 on 1,600 held-out frames
# from four catalogs:
#
#     predicted   mean +0.582 EV   std 0.364
#     actual      mean +0.957 EV   std 0.858      <- the model spans 42% of the real range
#     bias        -0.375 EV  (every photo rendered darker than the photographer made it)
#     correlation  0.689     (it IS reading the photograph -- only the scale is wrong)
#
# Fitted on two catalogs and validated on the OTHER two, so this is not a self-graded fit:
#
#                      raw MAE          calibrated        bias
#     fit  (n=800)     0.497 EV    ->   0.432 EV     -0.208 -> +0.000
#     val  (n=800)     0.511 EV    ->   0.425 EV     -0.175 -> +0.007
#
# The slope is what undoes the shrinkage; the intercept re-centres it. Set
# CULLEDIT_EXPOSURE_CAL_SLOPE=1 and _INTERCEPT=0 to return to the raw model output.
# These are the FALLBACK figures, measured against the exposure model shipped on
# 2026-09-11. They are only used until a Learner push writes its own: every push now refits
# the de-shrink from its held-out clusters and stores it in slider_routing.json, because a
# constant fitted to one model is wrong for the next one -- and the next one is precisely
# what "the Learner improves it" produces.
EXPOSURE_CAL_SLOPE = float(os.environ.get("CULLEDIT_EXPOSURE_CAL_SLOPE", "1.783"))
EXPOSURE_CAL_INTERCEPT = float(os.environ.get("CULLEDIT_EXPOSURE_CAL_INTERCEPT", "-0.150"))


def _exposure_calibration() -> tuple[float, float]:
    """(slope, intercept) for the model currently installed.

    Prefers the calibration the last push measured for ITS OWN model; falls back to the
    figures above when no push has written one yet. An explicit env override always wins,
    so the whole mechanism can be switched off with SLOPE=1 INTERCEPT=0.
    """
    if ("CULLEDIT_EXPOSURE_CAL_SLOPE" in os.environ
            or "CULLEDIT_EXPOSURE_CAL_INTERCEPT" in os.environ):
        return EXPOSURE_CAL_SLOPE, EXPOSURE_CAL_INTERCEPT
    try:
        from ..training.predict import NUMPY_MODEL
        import json as _json
        doc = _json.loads(Path(NUMPY_MODEL).with_name("slider_routing.json").read_text())
        cal = (doc.get("calibration") or {}).get("exposure") or {}
        slope, intercept = float(cal["slope"]), float(cal["intercept"])
        if 0.5 <= slope <= 4.0:
            return slope, intercept
    except Exception:                                    # noqa: BLE001
        pass
    return EXPOSURE_CAL_SLOPE, EXPOSURE_CAL_INTERCEPT


def _calibrate_learned_exposure(ev: float) -> float:
    """Undo the regression shrinkage in the learned absolute exposure.

    Applied ONLY to the learned path -- the one the Trained-edits Exposure switch gates. The
    auto-tone fallback (AI Exposure) measures the photograph's own histogram and carries no
    such shrinkage, so calibrating it too would double-count.
    """
    try:
        slope, intercept = _exposure_calibration()
        return intercept + slope * float(ev)
    except (TypeError, ValueError):
        return float(ev)

# Exposure normalisation limits (EV / Lightroom stops). Darkening was raised from a
# near-disabled -0.35 to -1.20 (2026-07-19): over-bright originals were staying bright while
# dark ones got lifted, leaving the gallery inconsistent. `_EXPO_DARKEN_BIAS` softens (not
# blocks) darkening so a mildly-bright frame isn't over-pulled. All env-tunable.
# These module-level defaults are fallbacks; actual values come from edit_settings at runtime.
# Expanded defaults to match human editing range: -2.0 to +3.0 EV.
_EXPO_DARKEN_BIAS = float(os.environ.get("CULLEDIT_EXPO_DARKEN_BIAS", "0.65"))
_EXPO_DARKEN_MAX = float(os.environ.get("CULLEDIT_EXPO_DARKEN_MAX", "-2.0"))
_EXPO_BRIGHTEN_MAX = float(os.environ.get("CULLEDIT_EXPO_BRIGHTEN_MAX", "3.0"))
# Final clamp on the model+auto blend written to the catalog.
_EXPO_RESOLVED_MIN = float(os.environ.get("CULLEDIT_EXPO_RESOLVED_MIN", "-2.0"))
_EXPO_RESOLVED_MAX = float(os.environ.get("CULLEDIT_EXPO_RESOLVED_MAX", "3.0"))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _camera_tint_residual(f: Frame) -> float:
    """Camera-aware magenta (+) / green (-) tint residual, applied ON TOP of the as-shot
    anchor.

    DISABLED by design (2026-09): the trained WB model is the authority for tint and it is
    free to learn each body's behaviour from the training data. A hard-coded brand offset
    (e.g. "+8 magenta for Sony") would override that learned prediction and fight the model
    on bodies it already got right. Re-enable with CULLEDIT_WB_CAMERA_TINT_RESIDUAL=1.
    """
    if os.environ.get("CULLEDIT_WB_CAMERA_TINT_RESIDUAL") != "1":
        return 0.0
    if not f.camera:
        return 0.0
    try:
        from .camera_identity import identify
        ident = identify(None, f.camera)
    except Exception:                                   # noqa: BLE001 — never fail WB
        return 0.0
    if ident.manufacturer != "sony":
        return 0.0
    # Sony AWB reads greenish; add magenta to return skin to neutral. Strong enough to be
    # visible (the reported symptom is a strong green cast) yet still bounded so it can
    # never dominate the photo — as-shot and the model remain the primary signals.
    return +8.0


def _auto_exposure(preview_path: str, scene_key: str = None) -> float:
    """Content-aware exposure correction (EV / Lightroom stops) from the preview.

    Brings the midtones toward a proper key while softly protecting highlights and
    shadows: small speculars (candles/lights) don't block exposing the subject, but
    a genuinely bright/dark frame is not over-pushed. Used to fill in / correct the
    trained model's exposure, which is often a weak near-zero constant.

    For backlit outdoor scenes (bimodal histogram: bright sky + dark subject),
    uses the darker mode (subject) instead of global median.
    """
    if not preview_path:
        return 0.0
    try:
        from PIL import Image
        with Image.open(preview_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        return 0.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    
    # Detect backlit outdoor: bimodal histogram (bright sky + dark subject)
    # If detected and scene is outdoor, use darker mode for exposure
    outdoor_scenes = {"daylight_direct", "daylight_overcast", "open_shade", "flash_dominant"}
    is_outdoor = scene_key in outdoor_scenes
    key = float(np.median(lum))
    
    if is_outdoor:
        # Check for bimodal distribution using histogram peaks
        hist, bins = np.histogram(lum.flatten(), bins=64, range=(0.0, 1.0), density=True)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        # Find peaks in histogram
        try:
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(hist, distance=8, prominence=0.02)
            if len(peaks) >= 2:
                # Bimodal: sort peaks by position, check if well separated
                peak_lums = bin_centers[peaks]
                peak_heights = hist[peaks]
                # Check if we have a dark peak and a bright peak well separated
                if peak_lums[-1] - peak_lums[0] > 0.35:
                    # Use the darker peak (subject) for exposure
                    dark_peak = peak_lums[0]
                    # Weight by peak height but favor darker peak for backlit
                    key = dark_peak
                    log.debug("_auto_exposure: backlit detected for %s, using dark peak %.3f instead of median %.3f",
                              preview_path, dark_peak, float(np.median(lum)))
        except Exception:
            pass  # Fall back to median if scipy not available or detection fails
    
    # Use user-configurable target luminance (default 0.45, editable via expo_face_target)
    target = _es_get("expo_face_target")
    # Stops describe linear light, not the display-encoded preview values.
    from .light_meter import linear
    raw = float(np.log2(float(linear(np.asarray(target))) /
                       max(float(linear(np.asarray(key))), 1e-4)))
    
    # SOFT dead zone, not a cliff. The old hard cutoff (|raw| < 0.16 -> 0, else full)
    # meant a photo at median 0.44 got nothing while one at 0.40 got a jump — that hard
    # edge is exactly the "sometimes it exposes, sometimes it doesn't". Instead the
    # correction ramps smoothly up from zero, so two similar frames get two similar
    # (small) corrections and the transition is invisible.
    mag = abs(raw)
    t = _clamp((mag - 0.06) / (0.30 - 0.06), 0.0, 1.0)
    soft = t * t * (3.0 - 2.0 * t)                      # smoothstep 0.06 -> 0.30
    if soft <= 0.0:
        return 0.0

    # Use user-configurable highlight protection threshold (expo_blown_limit, default 0.12)
    blown_limit = _es_get("expo_blown_limit")
    brighten_max = _es_get("expo_brighten_max")
    darken_max = _es_get("expo_darken_max")
    brighten_only = _es_get("expo_brighten_only") > 0.5
    bright_boost = _es_get("expo_bright_boost")
    
    if raw > 0:  # brighten dark frames (protect highlights: ignore tiny speculars)
        # blown_limit is an allowed FRACTION, not a luminance threshold.
        frac_bright = float(np.mean(lum > 0.98))
        protection = _clamp(1.0 - frac_bright / max(blown_limit, 0.001), 0.30, 1.0)
        ev = raw * soft * protection
    else:        # darken over-bright frames — protect real shadows, ignore tiny crushed pixels
        if brighten_only:
            # User wants to keep bright photos at neutral exposure + tiny boost
            return bright_boost
        frac_dark = float(np.mean(lum < 0.05))
        ev = raw * soft * _EXPO_DARKEN_BIAS * _clamp(1.0 - frac_dark * 4.0, 0.30, 1.0)
    # Normalise both ways: lift dark frames, bring over-bright frames DOWN. Darkening used to
    # be near-disabled (-0.35 and 0.4 bias), which left over-exposed photos untouched and
    # the gallery inconsistent; it is now a real (still protected) correction.
    # Removed 0.9 factor to allow full user-configured range (-1.25 to +1.25).
    # Final clamp in resolve_job applies the user limits.
    return _clamp(ev, darken_max, brighten_max)


def _validate_exposure_delta(
    f: Frame,
    predicted_delta: float,
    starting_ev: float,
    scene_key: str = None,
) -> float:
    """Validate the predicted exposure delta against image content.

    Checks:
    - Face luminance: if face is too dark/bright, adjust delta
    - Highlight clipping: prevent blowing out highlights (skin, white dress, sky)
    - Backlit: prioritize subject over background
    - Flash: protect face from flash clipping
    - No-face: use subject/scene luminance instead of face
    - Exposure/Shadows/Blacks separation: don't increase Exposure for dark shadows
      when face is already correct (leave for Shadows/Blacks)

    Returns validated delta (may be reduced/increased from predicted).
    """
    if not f.preview_path:
        return predicted_delta

    try:
        from PIL import Image
        with Image.open(f.preview_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        return predicted_delta

    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = lum.shape

    # Estimate face region (center-upper area for portraits)
    # In production, use actual face detection from layer3/vision
    face_y1, face_y2 = int(h * 0.15), int(h * 0.65)
    face_x1, face_x2 = int(w * 0.25), int(w * 0.75)
    face_region = lum[face_y1:face_y2, face_x1:face_x2]
    face_lum = float(np.median(face_region)) if face_region.size > 0 else float(np.median(lum))

    # Subject luminance (central area)
    subj_y1, subj_y2 = int(h * 0.2), int(h * 0.8)
    subj_x1, subj_x2 = int(w * 0.2), int(w * 0.8)
    subject_region = lum[subj_y1:subj_y2, subj_x1:subj_x2]
    subject_lum = float(np.median(subject_region)) if subject_region.size > 0 else face_lum

    # Background (edges)
    bg_mask = np.ones_like(lum, dtype=bool)
    bg_mask[subj_y1:subj_y2, subj_x1:subj_x2] = False
    bg_lum = float(np.median(lum[bg_mask])) if np.any(bg_mask) else subject_lum

    # Highlight analysis
    frac_bright = float(np.mean(lum > 0.98))
    frac_very_bright = float(np.mean(lum > 0.95))
    face_frac_bright = float(np.mean(face_region > 0.98)) if face_region.size > 0 else 0.0
    face_frac_very_bright = float(np.mean(face_region > 0.95)) if face_region.size > 0 else 0.0

    # Backlit detection: bright background, dark subject
    is_backlit = bg_lum > subject_lum * 2.0 and bg_lum > 0.6

    # Flash detection
    flash_fired = False
    if f.flash is not None:
        if isinstance(f.flash, int):
            flash_fired = bool(f.flash & 0x1)
        elif isinstance(f.flash, str):
            flash_fired = "fire" in f.flash.lower() and "not" not in f.flash.lower()

    # Scene type
    is_outdoor = scene_key in ("daylight_direct", "daylight_overcast", "overcast", "open_shade", "flash_dominant", "golden_hour")
    is_indoor = scene_key in ("tungsten_indoor", "window_indoor", "mixed_indoor")

    validated_delta = predicted_delta
    final_exposure = starting_ev + predicted_delta

    # --- 1. Face priority ---
    target_face_lum = 0.48  # Target face luminance in linear space
    face_lum_after = min(1.0, face_lum * (2.0 ** predicted_delta))

    if face_lum_after < 0.35 and predicted_delta <= 0:
        # Face would be too dark and we're not brightening -> allow brightening
        needed = np.log2(target_face_lum / max(face_lum, 0.01))
        if needed > predicted_delta:
            # Check highlight headroom
            if frac_very_bright < 0.15 and face_frac_very_bright < 0.1:
                validated_delta = max(validated_delta, min(needed, 1.0))

    elif face_lum_after > 0.70 and predicted_delta >= 0:
        # Face would be too bright and we're brightening -> reduce
        validated_delta = min(validated_delta, 0.0)

    # --- 2. Highlight protection ---
    # If brightening would clip highlights, reduce delta
    if validated_delta > 0:
        # Allow some clipping for speculars, but protect skin/face
        max_bright_frac = 0.12  # 12% pixels > 0.98
        if frac_bright > max_bright_frac:
            # Reduce delta proportionally
            reduction = (frac_bright - max_bright_frac) * 2.0
            validated_delta = max(0.0, validated_delta - reduction)

        # Face highlight clipping
        if face_frac_bright > 0.05:
            validated_delta = min(validated_delta, 0.0)

    # --- 3. Backlit handling ---
    if is_backlit and is_outdoor:
        # Subject is priority - allow more positive delta if subject is dark
        if subject_lum < 0.35 and validated_delta < 0.5:
            # But protect background highlights
            if frac_bright < 0.15:
                validated_delta = max(validated_delta, 0.5)

    # --- 4. Flash handling ---
    if flash_fired and is_indoor:
        # Indoor flash - protect face from clipping
        if face_frac_very_bright > 0.02 and validated_delta > 0:
            validated_delta = min(validated_delta, 0.0)
        # If face is dark, allow moderate brightening
        elif face_lum < 0.35 and validated_delta < 0.3:
            validated_delta = max(validated_delta, 0.3)

    # --- 5. Exposure vs Shadows/Blacks separation ---
    # Don't increase Exposure just because shadows/background are dark
    # when face/subject is already correctly exposed
    if face_lum > 0.40 and face_lum < 0.60 and validated_delta > 0.3:
        # Face is well-exposed, but we're adding significant positive exposure
        # This likely means shadows/background are dark - leave for Shadows/Blacks
        validated_delta = min(validated_delta, 0.3)

    if subject_lum > 0.40 and subject_lum < 0.60 and validated_delta > 0.4:
        validated_delta = min(validated_delta, 0.4)

    # --- 6. OOD / extreme prediction guard ---
    # If prediction is far outside normal range, clamp it
    normal_range = 2.0  # EV
    if abs(validated_delta) > normal_range:
        log.warning("Exposure delta %.2f outside normal range for %s, clamping", validated_delta, f.basename)
        validated_delta = _clamp(validated_delta, -normal_range, normal_range)

    # --- 7. No-face fallback ---
    # If no reliable face detection, use subject luminance
    if face_region.size == 0 or face_region.size < 100:
        if subject_lum < 0.30 and validated_delta <= 0:
            needed = np.log2(0.42 / max(subject_lum, 0.01))
            if needed > validated_delta:
                validated_delta = max(validated_delta, min(needed, 1.0))

    log.debug("Exposure validation for %s: pred=%.3f, valid=%.3f, face_lum=%.3f, bg_lum=%.3f, backlit=%s, flash=%s",
              f.basename, predicted_delta, validated_delta, face_lum, bg_lum, is_backlit, flash_fired)

    return validated_delta


# Below this spread (Kelvin) across a lighting cluster, the camera's as-shot WB is not
# reacting to the scene at all — it is a locked manual Kelvin.
FIXED_WB_STDEV_K = 25.0


def _wb_anchor(f: Frame, use_measured: bool = False) -> float:
    """The Kelvin anchor a frame's WB is resolved from.

    Two different questions the RAW can answer, and they are not interchangeable:

      as-shot   the WB the camera was SET to. When the camera is on auto this is its
                estimate of the light and it is excellent — held out against 200 of the
                photographer's own edits it lands within 189 K. When the photographer
                locks a manual Kelvin it is byte-identical on every frame of the wedding
                (stdev 0), describes their dial and not the light, and anchoring to it is
                what gave every photo the same white balance.

      measured  the camera's own AWB reading of the SCENE, which Canon records even in
                manual mode. It keeps tracking the light (stdev ~163 K over the same
                locked-WB frames), so it is the only per-frame signal there.

    `use_measured` is decided per lighting cluster by looking at which one actually
    varies — see resolve_job. Both go through the same conversion, so both are on
    Lightroom's scale and both carry a tint.
    """
    # The automatic eyedropper wins when it found a trustworthy neutral OBJECT. It is
    # measured off the sensor, so unlike every metadata anchor it is immune to the
    # per-body conversion bias that split one wedding 5632 K / 4353 K across two Canon
    # bodies. It reports None unless its own confidence gate passed, so this is a no-op
    # on frames with nothing neutral in them — the existing stack then runs unchanged.
    eye = getattr(f.wb, "temp_eyedrop", None)
    if eye and 1500.0 <= float(eye) <= 20000.0:
        return float(eye)
    if use_measured:
        m = f.wb.temp_measured_raw
        if m and 1500.0 <= float(m) <= 20000.0:
            return float(m)
    raw = f.wb.temp_from_raw
    if raw and 1500.0 <= float(raw) <= 20000.0:
        return float(raw)
    # Fallbacks: Canon's own Kelvin numbers. These are on Canon's scale rather than
    # Adobe's and carry no tint, so they are a last resort for RAWs LibRaw can't open.
    meas = f.wb.color_temp_measured
    if meas and 2000.0 <= float(meas) <= 12000.0:
        return float(meas)
    return float(f.wb.color_temp_as_shot or 5500.0)


def _learned_temperature_anchor(f: Frame) -> Optional[float]:
    """Reference used by the temperature training target, before neutral refinements."""
    for value in (f.wb.temp_from_raw, f.wb.color_temp_as_shot):
        if value is not None and 1500.0 <= float(value) <= 20000.0:
            return float(value)
    return None


def _has_as_shot_reading(f: Frame) -> bool:
    """Does this frame carry a white balance the camera actually measured?

    False when the file's neutral held no illuminant (already-balanced pixels) or the reading
    was at Lightroom's tint rail — both are refused upstream (ingest/preview_decode.py,
    ingest/exif.py), so `temp_from_raw` is simply absent. Such a frame must borrow its scene's
    anchor rather than fall back to a flat 5500 K.
    """
    for value in (getattr(f.wb, "temp_eyedrop", None), f.wb.temp_measured_raw, f.wb.temp_from_raw):
        if value and 1500.0 <= float(value) <= 20000.0:
            return True
    return False


def _tint_anchor(f: Frame, use_measured: bool = False) -> float:
    """The tint a frame's WB is resolved from.

    This used to be a hard-coded 0.0, because the Canon MakerNote tags carry no tint —
    so every photo was anchored on neutral and could only be nudged +-10, while the
    photographer's own edits run -52..+46 with a median of +6. Tint was, in effect, never
    computed at all. The RAW's neutral has always contained it.
    """
    # The eyedropper's tint comes from the same measured neutral as its temperature —
    # they must not be taken from different anchors, or the pair describes no real light.
    eye = getattr(f.wb, "tint_eyedrop", None)
    if eye is not None and -150.0 <= float(eye) <= 150.0:
        return float(eye)
    if use_measured:
        m = f.wb.tint_measured_raw
        if m is not None and -150.0 <= float(m) <= 150.0:
            return float(m)
    t = f.wb.tint_from_raw
    if t is not None and -150.0 <= float(t) <= 150.0:
        return float(t)
    # Fallback to catalog's as-shot tint (from Lightroom develop settings) when available.
    # This preserves per-photo tint variation from the photographer's original metadata.
    cat_tint = getattr(f.wb, "color_tint_as_shot", None)
    if cat_tint is not None and -150.0 <= float(cat_tint) <= 150.0:
        return float(cat_tint)
    return 0.0


def _camera_was_metering(frames: List[Frame]) -> bool:
    """Did the camera's as-shot WB actually react to the light, or is it a locked dial?

    A spread of zero across a whole lighting cluster means the photographer fixed the
    Kelvin. The value is then a constant that says nothing about the scene, and the
    measured reading has to take over.
    """
    vals = [float(f.wb.temp_from_raw) for f in frames if f.wb.temp_from_raw]
    if len(vals) < 3:
        return True                     # too few to tell; as-shot is the better default
    return statistics.pstdev(vals) > FIXED_WB_STDEV_K


def _tier_for(conf: float, has_prediction: bool, has_anchor: bool) -> str:
    if not has_prediction:
        return TIER_POOL
    if conf >= 0.8 and has_anchor:
        return TIER_EXACT
    if conf >= 0.5:
        return TIER_STRONG
    return TIER_ESTIMATE


# The model's exposure slider is `exposure_delta` (develop_params.TARGET_NAMES); older routing
# files and callers say `exposure`. A switch must turn off BOTH spellings, and Basic Settings
# must never take Exposure with it.
_EXPOSURE_NAMES = frozenset(("exposure_delta", "exposure"))
_WB_NAMES = frozenset(("temp_delta", "tint_delta"))


def disabled_trained_targets(trained_enabled: dict) -> set:
    """Sliders whose trained prediction must NOT be used, from the Trained-edits switches."""
    disabled = set()
    if not trained_enabled.get("white_balance", True):
        disabled |= _WB_NAMES
    if not trained_enabled.get("exposure", True):
        disabled |= _EXPOSURE_NAMES
    if not trained_enabled.get("basic", True):
        disabled |= set(TARGET_NAMES) - _WB_NAMES - _EXPOSURE_NAMES
    return disabled


def without_disabled_targets(pred, disabled: set):
    """A copy of `pred` with the switched-off sliders removed (never mutates shared predictions)."""
    return StylePrediction(
        0.0 if "temp_delta" in disabled else pred.temp_delta,
        0.0 if "tint_delta" in disabled else pred.tint_delta,
        0.0 if disabled & _EXPOSURE_NAMES else pred.exposure_delta,
        pred.confidence, pred.source,
        {k: v for k, v in pred.absolute_sliders().items() if k not in disabled},
        tint_is_absolute=(getattr(pred, "tint_is_absolute", False) and "tint_delta" not in disabled))


@layer3.cached_skin_masks()
def resolve_job(job: Job, cfg: WBConfig = SETTINGS.wb, progress_cb=None) -> Job:
    """`progress_cb(stage, done, total, message)`, when given, is called periodically
    during the per-frame resolution pass (the one that reads every preview for Layer 3's
    skin/gray-world analysis — real, non-trivial work per photo). Additive: every
    existing caller that doesn't pass it is unaffected. Added because the delivery
    pipeline was calling this with NO progress callback at all, over every frame in the
    job, leaving the UI's progress bar frozen at whatever it last showed for however
    long this genuinely takes — "stuck at 0%" was real, not cosmetic.
    """
    if not job.frames:
        job.errors.append("Cannot resolve WB: no frames")
        return job

    if progress_cb:
        progress_cb("wb_prepare", 0, len(job.frames), "Preparing white balance…")
    opts = job.options or {}

    def _slider(key, default=0.0):
        try:
            return float(opts.get(key, default) or default)
        except (TypeError, ValueError):
            return default

    # Consistency settings from edit_settings (UI panel) with env fallbacks
    CONSISTENT_WARMTH_K = _es_get("wb_consistent_warmth_k")
    CONSISTENT_EXPO_BIAS_EV = _es_get("expo_gallery_bias_ev")
    CONSISTENCY_MODE_VAL = _es_get("consistency_mode")

    # Legacy single-slider warmth (wb_warmth). Applied globally to all photos.
    # Neutral anchor is UNAFFECTED — this only offsets it globally.
    legacy = _slider("wb_warmth")
    def _warmth_k(slider) -> float:
        return WB_BIAS_K + max(-1.0, min(1.0, float(slider or 0) / 100.0)) * WB_WARMTH_MAX_K

    warmth_k = _warmth_k(legacy)

    indoor_k = _warmth_k(_slider("wb_warmth_indoor", legacy))
    outdoor_k = _warmth_k(_slider("wb_warmth_outdoor", legacy))

    def _warmth_for(frame) -> float:
        scene, _ = classify_scene(_frame_exif(frame))
        if scene in {"tungsten_indoor", "window_indoor", "mixed_indoor"}:
            return indoor_k
        if scene in {"daylight_direct", "daylight_overcast", "open_shade", "flash_dominant"}:
            return outdoor_k
        # Unknown lighting: retain the legacy global control; do not guess the scene.
        return warmth_k

    # Only an explicit photographer adjustment offsets measured neutral.
    tint_offset = _clamp(_slider("wb_tint"), -100.0, 100.0)

    # Opt-in skin neutralization. Off by default, and that default is evidence-based: a
    # bounded skin correction, tested three ways against the photographer's own edits,
    # made WB LESS accurate on average (their delivered grade is cooler than "neutral
    # skin"). It exists for the photographer who wants faces pulled off a clear blue/orange
    # cast and will judge it by eye. It is bounded so it can never create a cast of its own.
    skin_wb = bool(opts.get("wb_skin", False))

    # Per-catalog photographer WB style: a learned neutral->grade map (see wb_style). It is
    # passed in per run as a dict (learned from the catalog being edited) or, absent that,
    # the stored one is used. `wb_style_apply=False` turns it off. Only a self-validated,
    # usable style is applied; otherwise this stays None and WB behaves exactly as before.
    from . import wb_style as _wbs
    _style = None
    if opts.get("wb_style_apply", True):
        _sd = opts.get("wb_style")
        if isinstance(_sd, dict):
            cand = _wbs.WBStyle.from_dict(_sd)
            _style = cand if cand.usable else None
        elif _sd is None:
            # Fall back to a stored style ONLY when it was learned from THIS catalog. A WB
            # style is per-catalog/per-lighting — applying eternal-wedding's cool grade to a
            # different shoot would be exactly the "global cool wrecks other scenes" bug the
            # per-catalog design exists to avoid. So a name mismatch means: don't apply.
            stored = _wbs.load()
            job_cat = (os.path.basename(job.catalog_path)
                       if getattr(job, "catalog_path", None) else None)
            if stored and job_cat and stored.catalog == job_cat:
                _style = stored
            elif job_cat and opts.get("wb_style_learn", False):
                # AUTOMATIC per-catalog learning: the first time a catalog is edited, learn
                # its neutral->grade style from the photographer's own past edits, cache it
                # (keyed by catalog name), and apply. Measured 291 K held-out on the eternal-
                # wedding catalog vs the 417 K neutral baseline. Self-validated inside
                # `learn_from_catalog`, so it only applies when it beats the neutral; and
                # BEST-EFFORT — any failure (offline RAWs, tiny catalog) just means no
                # correction, never a broken edit. Cached, so only the first edit pays for it.
                try:
                    learned = _wbs.learn_from_catalog(job.catalog_path)
                    if learned.usable:
                        _wbs.save(learned)
                        _style = learned
                        log.info("wb_style auto-learned for %s: temp a=%.3f b=%.0f (%d pairs, "
                                 "held-out %.0f->%.0f K)", job_cat, learned.temp_a,
                                 learned.temp_b, learned.n_pairs,
                                 learned.temp_err_identity or 0, learned.temp_err_learned or 0)
                except Exception as e:
                    log.warning("wb_style auto-learn failed for %s (%s)", job_cat, e)

    job.state = JobState.RESOLVING_WB.value
    job.save()

    # Lazily load the slow Canon WB MakerNote tags now (deferred from import).
    _ensure_wb_tags(job)

    predictor = StylePredictor()
    # Which sliders the model was actually taught. Anything else it "predicts" as a
    # confident 0.0 that would flatten the photo (or the preset) if we trusted it.
    learned = set(predictor.learned_targets())
    from ..training.learner_links import selected_scopes
    trained_enabled = opts.get("learned_scopes") or selected_scopes()
    disabled_targets = disabled_trained_targets(trained_enabled)
    learned -= disabled_targets
    if not trained_enabled.get("white_balance", True):
        _style = None
    log.info("Style model learned %d/%d sliders; the rest fall back to auto-tone: %s",
             len(learned), len(TARGET_NAMES),
             sorted(set(TONE_KEYS) - learned) or "none")

    # --- pass 0: ONE stable WB anchor per lighting session -------------------
    # The camera's per-frame measurement drifts with subject colour (a big red
    # lehenga skews the reading), so two photos of the SAME scene come out with
    # different white balance — "wb for every photo is not consistent". Taking the
    # MEDIAN measured temp across the lighting cluster gives one accurate, stable
    # anchor per scene: consistent inside a session, still different between
    # sessions (warm marquee vs daylight), and immune to per-frame outliers.
    _by_cid: Dict[int, List[Frame]] = {}
    for f in job.frames:
        _by_cid.setdefault(f.cluster_id if f.cluster_id is not None else -1, []).append(f)
    # Per shoot: was the camera metering the light, or locked to a manual Kelvin?
    #
    # On a locked shoot the as-shot value is a constant, so it cannot tell one scene from
    # another and the whole wedding would get a single white balance. The camera's MEASURED
    # levels do still track the light — but they must NOT be used as the absolute level,
    # and this is where the green came from.
    #
    # Canon's two readings are on different scales. Measured against as-shot on a real
    # locked shoot:
    #
    #     as-shot   5002 K   tint -3.4     (stdev 0    — the dial, no scene info)
    #     measured  6373 K   tint -9.3     (stdev 628  — tracks the light)
    #
    # A 1371 K and 6-point gap that has nothing to do with the light: it is the offset
    # between the two scales. Anchoring straight to the measured values shifted every photo
    # in the shoot green and warm, and — because the anchor SWITCHES per shoot — made two
    # folders come out systematically different from each other.
    #
    # So we take only what each reading is actually good for: the LEVEL from as-shot (which
    # is what Lightroom shows as "As Shot"), and the per-frame VARIATION from measured,
    # centred on its own median so the scale offset cancels exactly.
    use_measured = not _camera_was_metering(job.frames)

    m_temps = [f.wb.temp_measured_raw for f in job.frames if f.wb.temp_measured_raw]
    m_tints = [f.wb.tint_measured_raw for f in job.frames
               if f.wb.tint_measured_raw is not None]
    have_measured = use_measured and len(m_temps) >= 3
    if have_measured:
        m_temp_mid = statistics.median(m_temps)
        m_tint_mid = statistics.median(m_tints) if m_tints else 0.0
        base_temp = statistics.median([_wb_anchor(f) for f in job.frames])
        base_tint = statistics.median([_tint_anchor(f) for f in job.frames])
        log.info("WB: camera on a fixed Kelvin — holding the as-shot level "
                 "(%.0f K / tint %+.1f) and taking only the per-frame variation from its "
                 "measured reading.", base_temp, base_tint)

    # THE ANCHOR IS THE PHOTO'S OWN AS-SHOT WHITE BALANCE — nothing else.
    #
    # This used to add each frame's own deviation from the camera's MEASURED reading
    # (base + (measured_i - median_measured)), which is per-frame by construction: on a
    # locked-WB sequence it moved neighbouring photos apart by hundreds of Kelvin for no
    # visible reason. The measured reading still has a job — it is evidence for the SCENE's
    # correction below (and for detecting that the light actually changed) — but it never
    # moves one frame relative to its neighbours.
    def _anchor_temp_measured(f: Frame) -> float:
        return _wb_anchor(f)

    def _anchor_tint_measured(f: Frame) -> float:
        return _tint_anchor(f)

    # A FRAME WITH NO AS-SHOT READING BORROWS ITS SCENE'S, NOT A FLAT 5500 K.
    #
    # Some files carry no illuminant at all: the white balance is already applied to the
    # pixels and the neutral reads ~(1,1,1) (see wb/kelvin.neutral_has_illuminant). Measured
    # on this photographer's catalogs, that is 22-25 of every 40 photos on a Sony ILCE-7M4 /
    # ILCE-7RM5 and the Canon EOS-1D X in some shoots. Anchoring those on the converted value
    # gave ~2,200-2,600 K — the blue cast on a whole wedding — while the SAME rooms shot on a
    # Canon anchored at ~4,450 K, so one gallery came out in two different colours.
    #
    # The photographs in a lighting cluster are the same light, whatever body shot them, so a
    # frame without a reading takes the cluster's median reading from the frames that HAVE one
    # (this is also what makes two bodies agree). No anchored frame in the cluster: the shoot's
    # median. None anywhere: the old per-frame fallback, unchanged.
    anchored = [f for f in job.frames if _has_as_shot_reading(f)]
    shoot_temp = statistics.median([_anchor_temp_measured(f) for f in anchored]) if anchored else None
    shoot_tint = statistics.median([_anchor_tint_measured(f) for f in anchored]) if anchored else None
    if len(anchored) != len(job.frames):
        log.info("WB: %d of %d frames carry no as-shot reading — they take their lighting "
                 "cluster's median (%s K)", len(job.frames) - len(anchored), len(job.frames),
                 f"{shoot_temp:.0f}" if shoot_temp else "none available")

    def _cluster_median(members, fn, fallback):
        vals = [fn(m) for m in members if _has_as_shot_reading(m)]
        return statistics.median(vals) if vals else fallback

    cluster_anchor: Dict[int, float] = {
        cid: _cluster_median(members, _anchor_temp_measured,
                             shoot_temp if shoot_temp is not None
                             else statistics.median([_anchor_temp_measured(m) for m in members]))
        for cid, members in _by_cid.items()
    }
    # Tint drifts frame to frame for the same reason temperature does (the camera's AWB
    # re-reads a scene whose colours moved), so it gets the same treatment.
    cluster_tint: Dict[int, float] = {
        cid: _cluster_median(members, _anchor_tint_measured,
                             shoot_tint if shoot_tint is not None
                             else statistics.median([_anchor_tint_measured(m) for m in members]))
        for cid, members in _by_cid.items()
    }

    cluster_has_anchor = {cid: any(_has_as_shot_reading(m) for m in members)
                          for cid, members in _by_cid.items()}

    def _anchor_temp(f: Frame) -> float:
        if _has_as_shot_reading(f):
            f._wb_anchor_borrowed = False
            return _anchor_temp_measured(f)
        cid = f.cluster_id if f.cluster_id is not None else -1
        # Borrowed only when there was actually a reading to borrow — otherwise this frame has
        # no anchor at all and the old per-frame fallback stands (and says "none").
        f._wb_anchor_borrowed = bool(cluster_has_anchor.get(cid) or shoot_temp is not None)
        return cluster_anchor.get(cid, shoot_temp if shoot_temp is not None else _anchor_temp_measured(f))

    def _anchor_tint(f: Frame) -> float:
        if _has_as_shot_reading(f):
            return _anchor_tint_measured(f)
        cid = f.cluster_id if f.cluster_id is not None else -1
        return cluster_tint.get(cid, shoot_tint if shoot_tint is not None else _anchor_tint_measured(f))
    # Robust spread (median absolute deviation) of each cluster's tint AND temperature — the
    # yardsticks adaptive mode uses to tell a genuine per-photo change from measurement noise
    # (tint) and to confirm the LIGHT actually moved (temperature).
    cluster_tint_spread: Dict[int, float] = {}
    cluster_temp_spread: Dict[int, float] = {}
    for cid, members in _by_cid.items():
        tvals = [_anchor_tint(m) for m in members]
        tmed = cluster_tint[cid]
        cluster_tint_spread[cid] = (statistics.median([abs(v - tmed) for v in tvals])
                                    if len(tvals) > 1 else 0.0)
        kvals = [_anchor_temp(m) for m in members]
        kmed = cluster_anchor[cid]
        cluster_temp_spread[cid] = (statistics.median([abs(v - kmed) for v in kvals])
                                    if len(kvals) > 1 else 0.0)
    # Adaptive tint: default OFF (whole cluster -> median = gallery consistency). The edit
    # options can turn it on per run; the env sets the machine default.
    adaptive_tint = bool(opts.get("adaptive_tint", ADAPTIVE_TINT))

    # THE FACES SET THE WARMTH — ONCE PER SCENE, NOT ONCE PER PHOTO.
    #
    # Skin is the one thing in a wedding whose true colour we know, and under party lights the
    # camera's own reading is worth little. But applying a skin correction PER PHOTO is what
    # made neighbouring frames disagree (that is why LAYER3_WEIGHT was set to 0): measured over
    # 560 of the photographer's own edited photos, the per-photo correction varies by a median
    # of 189 K WITHIN one lighting scene.
    #
    # So the measurement stays per photo and the CORRECTION is the scene's median. Measured
    # against the photographer's own chosen temperatures (same 560 photos), median error:
    #
    #     no skin correction (the old default)   398 K
    #     per-scene skin, weight 0.75            379 K     <- this, and no added variation
    #     per-photo skin, weight 0.75            369 K        best error, 189 K of jitter
    #
    # Frames with no skin in them follow their scene, so a detail shot between two portraits
    # gets the same white balance as the portraits.
    _l3_cache: Dict[int, object] = {}

    def _skin_refine(frame: Frame):
        """This frame's own skin measurement (cached; the scene median is applied, not this)."""
        got = _l3_cache.get(id(frame))
        if got is None:
            got = layer3.refine(frame.preview_path, has_face=_frame_has_face(frame),
                                exif=_frame_exif(frame))
            _l3_cache[id(frame)] = got
        return got

    scene_skin: Dict[int, tuple] = {}
    if LAYER3_WEIGHT > 0:
        for cid, members in _by_cid.items():
            temps, tints = [], []
            for m in members:
                r = _skin_refine(m)
                if getattr(r, "method", "none") == "skin" and getattr(r, "skin_fraction", 0.0) > 0.01:
                    temps.append(float(r.temp_delta)); tints.append(float(r.tint_delta))
            if temps:
                scene_skin[cid] = (statistics.median(temps), statistics.median(tints))
        if scene_skin:
            log.info("WB: skin measured in %d of %d lighting scenes (median correction "
                     "%+.0f K) — applied per scene at weight %.2f",
                     len(scene_skin), len(_by_cid),
                     statistics.median([v[0] for v in scene_skin.values()]), LAYER3_WEIGHT)

    # --- BATCH OPTIMIZATION: extract features + predict for all frames in batch ---
    # This replaces the per-frame predictor.predict_from_preview() call with a single
    # batch feature extraction + batch prediction, ~10x faster.
    # Reuse the predictor whose learned-target contract was read above.
    schema = predictor.schema
    
    # Pre-compute metadata and feature extraction for all frames
    def _to_float(v):
        if v is None:
            return None
        try:
            if isinstance(v, str) and "/" in v:
                parts = v.split("/")
                if len(parts) == 2:
                    return float(parts[0]) / float(parts[1])
            return float(v)
        except (ValueError, ZeroDivisionError):
            return None

    frame_metas = []
    frame_features = []
    frame_paths = []
    for feature_index, f in enumerate(job.frames):
        if progress_cb:
            progress_cb("wb_features", feature_index, len(job.frames),
                        f"Reading editing features {feature_index + 1}/{len(job.frames)}…")
        meta = CameraMetadata(
            model=f.camera,
            lens=f.lens,
            iso=_to_float(f.iso),
            aperture=_to_float(f.aperture),
            shutter=_to_float(f.shutter),
            focal=_to_float(getattr(f, "focal", None)),
        )
        frame_metas.append(meta)
        frame_paths.append(f.preview_path or "")
        if f.preview_path:
            feats = schema.extract(f.preview_path, meta=meta)
            frame_features.append(feats)
        else:
            frame_features.append(None)
    
    # Batch predict
    valid_features = [f for f in frame_features if f is not None]
    batch_preds = []
    if valid_features:
        import numpy as np
        feat_array = np.array(valid_features, dtype=np.float32)
        batch_preds = predictor.predict_batch_from_features(feat_array)
    
    # Map batch predictions back to frames
    # For frames without preview path, fall back to single predict_from_preview call
    # so mocks in tests still work.
    #
    # All production paths must apply the same per-slider routing and WB overrides.
    # A batch base prediction is not the final learned prediction.
    frame_preds = []
    pred_idx = 0
    for f_idx, feats in enumerate(frame_features):
        f = job.frames[f_idx]
        cid = f.cluster_id if f.cluster_id is not None else -1
        as_shot_temp_i = (_learned_temperature_anchor(f)
                          if "temp_delta" in learned and _learned_temperature_anchor(f) is not None
                          else _anchor_temp(f) if _es_get("wb_gentle_warm")
                          else cluster_anchor.get(cid, _anchor_temp(f)))
        as_shot_tint_i = cluster_tint.get(cid, _anchor_tint(f))
        if feats is not None and predictor._onnx is None:
            pred = batch_preds[pred_idx]
            pred_idx += 1
            pred = predictor._maybe_v4(pred, f.preview_path or "", frame_metas[f_idx])
            pred = predictor._maybe_wb_x10(pred, f.preview_path or "", as_shot_temp_i,
                                           as_shot_tint_i, frame_metas[f_idx])
            pred = predictor._apply_routes(pred, f.preview_path or "", frame_metas[f_idx])
            frame_preds.append(pred)
        else:
            # No preview path: call predict_from_preview directly so mocks work
            pred = predictor.predict_from_preview(
                f.preview_path or "",
                as_shot_temp=as_shot_temp_i,
                as_shot_tint=as_shot_tint_i,
                meta=frame_metas[f_idx],
            )
            frame_preds.append(pred)

    # ONE WB CORRECTION PER LIGHTING SCENE.
    #
    # The anchor is each photo's own As-Shot white balance (above). The CORRECTION on top of
    # it — what the trained model asks for, plus the scene's skin measurement — is resolved
    # once per lighting cluster and applied to every frame in it, so a burst of the same
    # light cannot drift frame to frame. When the light genuinely changes, clustering has
    # already made that a different scene, which gets its own correction.
    #
    # A frame may still deviate, but only on evidence about THAT frame: its own prediction
    # must disagree with the scene by more than PER_PHOTO_EVIDENCE_MAD times the scene's own
    # spread AND the frame must carry a skin measurement (a face whose colour we can judge).
    # Even then the deviation is capped at PER_PHOTO_MAX_K, so it is a nudge, never a jump.
    _idx_of = {id(f): i for i, f in enumerate(job.frames)}
    _adjusted_preds = [without_disabled_targets(p, disabled_targets) if disabled_targets else p
                       for p in frame_preds]

    def _mad(values, centre):
        return statistics.median([abs(v - centre) for v in values]) if len(values) > 1 else 0.0

    # The scene resolves to ONE target temperature, not one shared delta.
    #
    # Each photo still starts from its OWN As-Shot reading (the training contract), but two
    # bodies read the same light differently — measured on this photographer's wedding, a Sony
    # and a Canon in one room read 1,000 K apart. Adding the same delta to both keeps that gap.
    # So the scene's target is the median of (each photo's own anchor + what the model asks
    # for that photo), and each frame's correction is whatever takes IT there. Same light ->
    # same final white balance, whatever shot it.
    scene_target_temp: Dict[int, float] = {}
    scene_tint_abs: Dict[int, float] = {}
    scene_temp_mad: Dict[int, float] = {}
    for cid, members in _by_cid.items():
        finals, tints = [], []
        for m in members:
            p = _adjusted_preds[_idx_of[id(m)]]
            anchor_m = (_learned_temperature_anchor(m)
                        if "temp_delta" in learned and _learned_temperature_anchor(m) is not None
                        else _anchor_temp(m))
            # A frame whose prediction failed still belongs to this light: it contributes its
            # anchor with no correction, rather than dropping out of its own scene.
            has_pred = p.source not in ("none", "")
            finals.append(float(anchor_m) + (float(p.temp_delta) if has_pred else 0.0))
            if has_pred:
                tints.append(float(p.tint_delta))
        if finals:
            scene_target_temp[cid] = statistics.median(finals)
            scene_temp_mad[cid] = _mad(finals, scene_target_temp[cid])
            if tints:
                scene_tint_abs[cid] = statistics.median(tints)
    if scene_target_temp:
        log.info("WB: one target per scene — %d scenes, median %.0f K (frames may deviate up "
                 "to %.0f K on their own skin evidence)", len(scene_target_temp),
                 statistics.median(list(scene_target_temp.values())), PER_PHOTO_MAX_K)

    _scene_vote: Dict[int, tuple] = {}

    def _scene_of_cluster(cid: int, f: Frame) -> tuple:
        """The lighting scene for this frame's cluster: the majority vote of its frames."""
        got = _scene_vote.get(cid)
        if got is None:
            votes = collections.Counter()
            confs: Dict[str, list] = {}
            for m in _by_cid.get(cid, [f]):
                k, c = classify_scene(_frame_exif(m))
                votes[k] += 1
                confs.setdefault(k, []).append(float(c))
            key = votes.most_common(1)[0][0]
            got = (key, statistics.median(confs[key]))
            _scene_vote[cid] = got
        return got

    def _scene_temp_delta_for(f: Frame, cid: int, anchor: float, own_delta: float) -> float:
        """The correction that takes THIS photo to its scene's target temperature."""
        target = scene_target_temp.get(cid)
        if target is None:
            return own_delta
        own_final = anchor + own_delta
        spread = scene_temp_mad.get(cid, 0.0)
        skin = _skin_refine(f)
        has_skin_evidence = (getattr(skin, "method", "none") == "skin"
                             and getattr(skin, "skin_fraction", 0.0) > 0.01)
        disagrees = abs(own_final - target) > max(PER_PHOTO_EVIDENCE_MAD * spread, PER_PHOTO_MIN_K)
        if has_skin_evidence and disagrees:
            target = target + _clamp(own_final - target, -PER_PHOTO_MAX_K, PER_PHOTO_MAX_K)
        return target - anchor

    def _scene_corrected(f: Frame, cid: int, own: float, kind: str) -> float:
        """Tint: the scene's value, with the same evidence rule as temperature."""
        scene = scene_tint_abs.get(cid)
        return own if scene is None else scene

    # --- pass 1: per-frame resolution (store intermediates, not debug yet) ---
    pool_temps: List[float] = []
    _total_frames = len(job.frames)
    for i, f in enumerate(job.frames):
        if progress_cb and (i % 25 == 0 or i == _total_frames - 1):
            progress_cb("wb", i + 1, _total_frames,
                       f"Resolving white balance… ({i + 1}/{_total_frames})")
        cid = f.cluster_id if f.cluster_id is not None else -1
        as_shot_temp = (_learned_temperature_anchor(f)
                        if "temp_delta" in learned and _learned_temperature_anchor(f) is not None
                        else _anchor_temp(f) if _es_get("wb_gentle_warm")
                        else cluster_anchor.get(cid, _anchor_temp(f)))
        cluster_med_tint = cluster_tint.get(cid, _anchor_tint(f))
        if PER_PHOTO_TINT:
            # Keep this frame's OWN measured neutral tint — the real per-photo signal.
            as_shot_tint = _anchor_tint(f)
        elif adaptive_tint:
            # Deviate from the cluster tint ONLY when the tint disagrees strongly AND the
            # colour temperature confirms the LIGHT actually changed (not a coloured subject);
            # otherwise hold the median for gallery consistency.
            lit = _lighting_changed(_anchor_temp(f), cluster_anchor.get(cid, _anchor_temp(f)),
                                    cluster_temp_spread.get(cid, 0.0))
            as_shot_tint = _adaptive_tint(_anchor_tint(f), cluster_med_tint,
                                          cluster_tint_spread.get(cid, 0.0), lit)
        else:
            as_shot_tint = cluster_med_tint
        has_anchor = (f.wb.temp_from_raw is not None
                      or f.wb.color_temp_as_shot is not None)

        # Use pre-computed batch prediction
        pred = frame_preds[i]
        if disabled_targets:
            pred = without_disabled_targets(pred, disabled_targets)
        has_prediction = pred.source != "none"
        f._temp_from_model = has_prediction and "temp_delta" in learned
        tier = _tier_for(pred.confidence, has_prediction, has_anchor)

        # Layer 3 (always run — it is required).
        has_face = bool(f.quality_score is not None and (f.blink_flag is not None))
        # We infer "has_face" from culling if available; otherwise Layer 3 will
        # still fall back to gray-world internally.
        exif = _frame_exif(f)
        l3 = _skin_refine(f)
        # Skin drives cool outdoor: raise the Layer-3 skin cap for shade/overcast so skin can warm a
        # blue face enough (gated by CULLEDIT_WB_SKIN_COOL_OUTDOOR; matches the widened bands). Other
        # scenes keep the default 500 K cap, so indoor/daylight behaviour is unchanged.
        _l3_cap = cfg.layer3_max_temp_delta_k
        if _SKIN_COOL and cfg.scene_priors_enabled:
            _sk_cap, _ = classify_scene(_frame_exif(f))
            if _sk_cap in ("open_shade", "overcast"):
                _l3_cap = max(_l3_cap, 900.0)
        # The SCENE's skin correction (median over its frames that actually contain skin), so
        # every photo of one light moves together. No skin anywhere in the scene -> no
        # correction, rather than this frame's own gray-world guess.
        _scene = scene_skin.get(cid)
        _l3_temp_src, _l3_tint_src = (_scene if _scene is not None else (0.0, 0.0))
        l3_temp = _clamp(_l3_temp_src, -_l3_cap, _l3_cap)
        l3_tint = _clamp(_l3_tint_src, -cfg.layer3_max_tint_delta, cfg.layer3_max_tint_delta)

        # WB correction on top of the camera's own reading.
        #
        # STALE COMMENT REMOVED (2026-09, WB model-layer audit): this used to say "both
        # weights default to 0 — every correction we applied made WB worse than the
        # anchor alone", describing the OLD model trained with a hard-coded 5500 K/tint-0
        # anchor. That model was since REBUILT camera-aware and re-measured LOSO
        # (MODEL_TEMP_WEIGHT's own comment above, kishor 1+2 train / kishor 3 held-out,
        # n=2500): temperature error dropped 842 K (as-shot alone) -> 385 K (weight
        # ~0.96, kept at 1.0); tint error dropped 6.57 -> 3.80 (weight 0.82, kept at 0.8).
        # The weights below are NOT 0 — see MODEL_TEMP_WEIGHT/MODEL_TINT_WEIGHT/
        # LAYER3_WEIGHT's own comments for the actual current defaults and why.
        l3_w = 0.0 if f._temp_from_model else LAYER3_WEIGHT
        # Confidence-aware fallback + ±500 K clamp on the model delta (final resolution
        # only; model/features/training untouched). OFF by default — see CONF_FALLBACK_ON:
        # the raw confidence is not yet calibrated, so enabling it now would disable the
        # model. When on, low confidence pulls toward the RAW neutral and an extreme delta
        # is bounded before it is ever applied.
        if CONF_FALLBACK_ON:
            eff_temp_delta, conf_factor, fb_used, fb_reason = _confidence_fallback(
                pred.temp_delta, pred.confidence)
        else:
            eff_temp_delta, conf_factor, fb_used, fb_reason = pred.temp_delta, 1.0, False, None
        # The scene decides the correction (see "ONE WB CORRECTION PER LIGHTING SCENE").
        _own_temp_delta = eff_temp_delta
        eff_temp_delta = _scene_temp_delta_for(f, cid, float(as_shot_temp), eff_temp_delta)

        # Temperature = DELTA-from-real-as-shot: model + Layer-3 refine the DELTA
        from ..training.target_contract import (spec as _tc_spec, TEMP_DELTA_LIMIT,
                                                EXPOSURE_LIMIT)
        _tc_clamp_exp = lambda v, lim: max(-lim, min(lim, float(v)))  # noqa: E731
        temp_delta = eff_temp_delta * MODEL_TEMP_WEIGHT + l3_temp * l3_w
        temp_delta = _clamp(temp_delta, -TEMP_DELTA_LIMIT, TEMP_DELTA_LIMIT)
        if temp_delta < 0:
            temp_delta = max(temp_delta * COOL_DAMP, -MAX_COOL_K)

        # Tint = ABSOLUTE (Phase 8A): when the checkpoint learned tint, its prediction
        # IS the final Lightroom tint. No tint anchor addition, no Layer-3 tint add,
        # and pass-1b re-centring skips these frames entirely. Fallback frames (no
        # learned tint) keep the legacy anchor+delta pipeline below.
        #
        # PRODUCTION WB REGRESSION FIX: this used to be decided ENTIRELY by
        # `"tint_delta" in learned` — a check with zero knowledge of wb_x10, driven only
        # by whether the BASE ridge/ONNX model happens to have learned tint. wb_x10's own
        # tint IS absolute (confirmed in _maybe_wb_x10 / wb_head.blend_with_camera) and
        # now says so explicitly via `pred.tint_is_absolute`, set only by wb_x10 and
        # nothing else — so this branch is no longer reached by accident for it, and every
        # other producer (V2 ridge/ONNX, V4) is completely unaffected: their gate is
        # exactly the `learned` check this always was.
        tint_learned_abs = (has_prediction and pred.source not in ("none", "")
                            and (getattr(pred, "tint_is_absolute", False)
                                 or "tint_delta" in learned))
        if tint_learned_abs:
            tint_final_abs = _tc_spec("tint_delta").clamp(
                _scene_corrected(f, cid, float(pred.tint_delta), "tint"))
            tint_delta = 0.0                     # nothing to add downstream
            l3_tint_used = 0.0
            as_shot_tint_eff = 0.0               # absolute: reconstruction = pred + 0
        else:
            tint_final_abs = None                # decided in the else-branch below
            l3_tint_used = l3_tint * l3_w
            as_shot_tint_eff = as_shot_tint

        f.wb_tier = tier
        _scene_dbg = None
        _no_anchor_dbg = None
        if not has_anchor:
            # No camera neutral to anchor to — the originals are offline and we're reading
            # Lightroom's rendered previews, which carry no WB information at all.
            #
            # There is still ONE thing to go on that does not need the RAW: the embedded
            # preview pixels. `classify_scene` itself cannot run here — it requires the
            # as-shot Kelvin reading, which is exactly what's missing (see
            # scene_classifier._as_shot_k / FALLBACK_CONFIDENCE) — but EV (from
            # aperture/shutter/ISO, already in EXIF the catalog carries regardless of RAW
            # access) gives a coarse indoor/outdoor light-level bucket, and Layer 3's
            # skin/gray-world measurement on the preview gives a real, photo-specific
            # correction. Combined, that beats leaving the camera's raw "As Shot" reading
            # untouched — which is what was silently happening before this fallback existed
            # (see the RISHI & KHUSHI SHN06235 case: WhiteBalance stayed "As Shot" at the
            # camera's own 4600 K/+14, an uncorrected tungsten-venue cast).
            #
            # Still deliberately conservative: an unclassifiable frame (ambiguous EV, no
            # flash signal) keeps the old behaviour exactly — None, "we have no opinion" —
            # rather than seed from a scene-blind flat 5500 K guess.
            bucket = None
            if _scene_flash_fired(_frame_exif(f)):
                bucket = "indoor"          # flash_dominant reads warm indoors (wb_scene_priors)
            else:
                ev = _scene_ev(_frame_exif(f))
                if ev is not None:
                    if ev <= EV_INDOOR_MAX:
                        bucket = "indoor"
                    elif ev >= EV_OUTDOOR_MIN:
                        bucket = "outdoor"
            if bucket is None:
                f.resolved_temp = None
                f.resolved_tint = None
            else:
                lo, hi = ((INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K) if bucket == "indoor"
                         else (OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K))
                base_t = (lo + hi) / 2.0
                skin = _skin_refine(f)
                method = getattr(skin, "method", "none")
                base_i = 0.0
                if method != "none":
                    base_t += float(skin.temp_delta)
                    base_i += float(skin.tint_delta)
                f.resolved_temp = _clamp(base_t, lo, hi)
                f.resolved_tint = _clamp(base_i, -25.0, 25.0)
                _no_anchor_dbg = {"bucket": bucket, "layer3_method": method, "band_k": [lo, hi]}
        else:
            # Resolve the NEUTRAL white balance only. The warmth + skin taste offsets are
            # applied later, in a final pass AFTER cluster smoothing — otherwise a warmed
            # indoor photo would feed the cluster/pool median and leak its warmth onto the
            # daylight photos, defeating the whole point of the Indoor/Outdoor scope.
            f.resolved_temp = _clamp(as_shot_temp + temp_delta, 2000.0, 12000.0)
            if tint_learned_abs:
                # CONTRACT: absolute learned tint written verbatim (±150 LR physical).
                cam_tint_resid = _camera_tint_residual(f)
                # Guarded camera correction: only pull a strongly-green learned tint back
                # toward neutral for a camera with a known green AWB bias (e.g. Sony).
                # A healthy learned tint is left untouched (contract preserved).
                if cam_tint_resid > 0 and float(tint_final_abs) < -5.0:
                    tint_final_abs = _clamp(
                        float(tint_final_abs) + cam_tint_resid, -150.0, 150.0)
                f.resolved_tint = _clamp(tint_final_abs, -150.0, 150.0)
                f.layer3["cam_tint_residual"] = round(float(cam_tint_resid), 1)
            else:
                fb_tint = pred.tint_delta * conf_factor * MODEL_TINT_WEIGHT + l3_tint_used
                fb_tint = _clamp(fb_tint, -MAX_TINT_SHIFT, MAX_TINT_SHIFT)
                # Start from the as-shot tint, apply the model delta, then add the small
                # camera-aware residual (e.g. Sony magenta to offset its green AWB bias).
                # As-shot stays the base; the camera residual only nudges it onto neutral skin.
                cam_tint_resid = _camera_tint_residual(f)
                f.resolved_tint = _clamp(
                    as_shot_tint_eff + fb_tint + cam_tint_resid, -150.0, 150.0)
                f.layer3["cam_tint_residual"] = round(float(cam_tint_resid), 1)
            # Bookkeeping for later passes: model-absolute tints are NEVER re-centred
            # or median-smoothed; fallback frames keep the legacy re-centre inputs.
            f._tint_from_model = tint_learned_abs
            f._tint_anchor = None if tint_learned_abs else as_shot_tint_eff
            f._tint_delta = 0.0 if tint_learned_abs else (
                f.resolved_tint - as_shot_tint_eff)
            # SCENE-PRIOR soft-clamp — per frame, BEFORE cluster-median (pass 2), so the
            # median operates on already-sane values. Classifies the lighting scene from
            # EXIF and pulls an out-of-band prediction into that scene's plausible band.
            # Inference-time only; behind the config flag (off => byte-identical output).
            if cfg.scene_priors_enabled:
                # ONE LIGHT, ONE PRIOR. The classifier reads each frame on its own, so within
                # a single lighting cluster it can call three frames "mixed_window_tungsten"
                # and the fourth "cool_led_venue" — and the prior then pulls that fourth frame
                # 1,300 K away from its neighbours (measured on this photographer's wedding).
                # The cluster IS the lighting scene, so the cluster's majority classification
                # decides the prior for every frame in it. Genuinely different light lands in
                # a different cluster, which gets its own prior.
                scene_key, scene_conf = _scene_of_cluster(cid, f)
                # WB-ONLY remap: an outdoor fill-flash frame must not be pulled toward
                # flash_dominant's close-up INDOOR band (3400-4200 K) — see
                # scene_classifier.wb_prior_scene_for's own docstring. Applied here, at
                # the white-balance prior lookup, and nowhere else — every exposure call
                # site (EV normalization, backlit detection, exposure weighting) keeps
                # calling classify_scene directly and still sees plain flash_dominant.
                scene_key, scene_conf = wb_prior_scene_for(scene_key, scene_conf, _frame_exif(f))
                pre_t, pre_i = f.resolved_temp, f.resolved_tint
                if not prior_applies(scene_key, scene_conf):
                    # Two cases pass straight through: the genuinely ambiguous
                    # `mixed_window_tungsten`, and the FALLBACK_CONFIDENCE case where
                    # `classify_scene` had no as-shot Kelvin at all. Neither is a reading
                    # we can defend pulling a prediction toward.
                    #
                    # This CANNOT be expressed as correction_strength 0 in the band table:
                    # apply_scene_prior computes _lerp(as_shot_temp_k, soft_temp, strength),
                    # so strength 0 returns the AS-SHOT temperature and throws the model's
                    # prediction away — the opposite of passing through. The skip has to be
                    # here, before the call.
                    clamped_t, clamped_i = f.resolved_temp, f.resolved_tint
                else:
                    # The prior lerps toward an AS-SHOT reference. That reference has to be
                    # the SCENE's (the cluster's median as-shot), not this frame's own —
                    # otherwise two bodies that read the same light 900 K apart get pulled
                    # back apart again, which is exactly the cross-camera gap this contract
                    # exists to close (measured: 360 K of re-divergence on a synthetic
                    # Sony/Canon scene, 1,029 K worst case on the real wedding).
                    _prior_ref_t = cluster_anchor.get(cid, as_shot_temp)
                    _prior_ref_i = cluster_tint.get(cid, as_shot_tint)
                    clamped_t, clamped_i = apply_scene_prior(
                        f.resolved_temp, f.resolved_tint, _prior_ref_t, _prior_ref_i,
                        scene_key, scene_conf)
                f.resolved_temp = _clamp(clamped_t, 2000.0, 12000.0)
                # Tint clamp is opt-in (see config): by default the prior fixes TEMPERATURE
                # only and leaves the per-photo tint intact, so it never re-pins tint.
                if cfg.scene_prior_clamp_tint:
                    f.resolved_tint = _clamp(clamped_i, -150.0, 150.0)
                log.debug("scene prior %s: scene=%s conf=%.2f  temp %.0f->%.0f  tint %.1f->%.1f",
                          f.basename, scene_key, scene_conf, pre_t, f.resolved_temp,
                          pre_i, f.resolved_tint)
                _scene_dbg = (scene_key, round(float(scene_conf), 3),
                              round(float(pre_t), 1), round(float(pre_i), 2))

# --- CONSISTENT WB WARMTH LOCK (after scene priors) ---
        # Smart warmth lock: only adds warmth when frame is cooler than target.
        # For outdoor scenes: target ~5500K (don't push beyond as-shot).
        # For indoor/cool scenes: target ~5000K (warm them up).
        # Scaled by CONSISTENCY_MODE_VAL.
        # Only applies when we have a camera WB anchor (has_anchor=True)
        if has_anchor and CONSISTENT_WARMTH_K != 0:
            lock_warmth = CONSISTENT_WARMTH_K * CONSISTENCY_MODE_VAL
            
            # Determine target warmth based on scene
            scene_key, _ = classify_scene(_frame_exif(f))
            is_outdoor = scene_key in ("daylight_direct", "daylight_overcast", "overcast", "open_shade", "flash_dominant", "golden_hour")

            if is_outdoor:
                # Outdoor: don't push beyond as-shot, only warm up to ~5500K max
                target_warmth = min(5500.0, f.resolved_temp + lock_warmth)
                added_warmth = max(0.0, target_warmth - f.resolved_temp)
            else:
                # Indoor/cool: warm up toward ~5000K
                target_warmth = 5000.0
                added_warmth = max(0.0, target_warmth - f.resolved_temp)
                added_warmth = min(added_warmth, lock_warmth)  # Cap at configured warmth
            
            if added_warmth > 1.0:
                f.resolved_temp = _clamp(f.resolved_temp + added_warmth, 2000.0, 12000.0)
                f.layer3["wb_consistent_warmth_lock_k"] = round(added_warmth, 1)

        # AI exposure — DELTA SEMANTICS: model predicts exposure_delta
        # (final_lightroom_exposure - starting_lightroom_exposure).
        # Starting exposure is the preset baseline / Lightroom value before manual adjustment.
        # Final = starting + predicted_delta.
        scene_key_for_exp = None
        if cfg.scene_priors_enabled:
            scene_key_for_exp, _ = classify_scene(_frame_exif(f))

        # Get starting exposure: from Frame (set during ingest from catalog preset detection)
        # or from XMP sidecar, or default to 0.0
        starting_ev = f.starting_exposure if f.starting_exposure is not None else 0.0

        if has_prediction and "exposure_delta" in learned:
            # CONTRACT: model predicts exposure_delta. Apply calibration, then clamp.
            from ..training.target_contract import EXPOSURE_LIMIT
            raw_delta = _calibrate_learned_exposure(pred.exposure_delta)
            blended_delta = float(_tc_clamp_exp(raw_delta, EXPOSURE_LIMIT))
            f.layer3_exp_learned_direct = True
        else:
            # Fallback: content-aware auto exposure (returns a correction delta)
            auto_delta = _auto_exposure(f.preview_path or "", scene_key_for_exp)
            if has_prediction and "exposure_delta" not in disabled_targets:
                # Scene-aware model weight: outdoor scenes trust auto more (model tends to
                # over-brighten mid-tones); indoor/flash trust model more (auto over-lifts).
                outdoor_scenes = {"daylight_direct", "daylight_overcast", "overcast", "open_shade", "flash_dominant"}
                indoor_scenes = {"tungsten_indoor", "window_indoor", "mixed_indoor"}

                if scene_key_for_exp in outdoor_scenes:
                    exp_weight = 0.3
                elif scene_key_for_exp in indoor_scenes:
                    exp_weight = 0.7
                else:
                    exp_weight = EXPOSURE_MODEL_WEIGHT

                model_delta = pred.exposure_delta if pred.exposure_delta >= 0 else pred.exposure_delta * 0.35
                blended_delta = auto_delta * (1.0 - exp_weight) + model_delta * exp_weight
            else:
                blended_delta = auto_delta

            f.layer3_exp_learned_direct = False

        # Camera EV normalization applies to the delta (correction), not absolute.
        if not f.layer3_exp_learned_direct:
            blended_delta = _ev_normalized_exposure(f, blended_delta, scene_key_for_exp)

        # Light meter check (only for correction-style path, not learned direct)
        meter = None
        if _es_get("wb_gentle_warm") and not f.layer3_exp_learned_direct:
            from . import light_meter
            skin = layer3._skin_mask_bisenet(f.preview_path) if f.preview_path and _frame_has_face(f) else None
            if not (job.clusters or {}).get("smart_preview"):
                meter = light_meter.analyze(f.preview_path, skin)
            if meter is not None:
                blended_delta = light_meter.exposure(blended_delta, meter)

        # Explicit user brightness limits and bias apply to the delta.
        blended_delta += _es_get("expo_bias")
        # Consistent gallery-wide exposure bias: applied AFTER per-photo auto/learned
        # exposure so every photo gets the same "brightness feel" while still
        # adapting to its scene lighting. Scaled by CONSISTENCY_MODE_VAL.
        blended_delta += CONSISTENT_EXPO_BIAS_EV * CONSISTENCY_MODE_VAL

        # ---- VALIDATION LAYER ----
        # Before finalizing, validate the predicted delta against image content
        # to protect faces, highlights, and handle backlit/flash scenarios.
        # The learned correction already includes camera and scene information.
        # Do not overwrite it using a central rectangle masquerading as a face
        # (or meter a Lightroom preview whose exposure is already baked in).
        # Trained exposure is checked once against detected faces and linear-light
        # luminance at delivery, when the final tone settings are available.
        validated_delta = blended_delta
        if not f.layer3_exp_learned_direct and not (job.clusters or {}).get("smart_preview"):
            validated_delta = _validate_exposure_delta(
                f, blended_delta, starting_ev, scene_key_for_exp)

        # Final exposure = starting + validated delta
        final_exposure = starting_ev + validated_delta
        f.resolved_exposure = round(float(_clamp(
            final_exposure, max(-EXPOSURE_LIMIT, _es_get("expo_darken_max")),
            min(EXPOSURE_LIMIT, _es_get("expo_brighten_max")))), 4)
        f.confidence = round(float(pred.confidence), 4)

        # Store the delta for debugging
        f.layer3["exp_predicted_delta"] = round(float(blended_delta), 4)
        f.layer3["exp_validated_delta"] = round(float(validated_delta), 4)
        f.layer3["exp_starting"] = round(float(starting_ev), 4)

        # Every other Lightroom slider the style model learned (absolute values).
        # See the Target-Contract block further below: learned sliders are written
        # verbatim; auto-tone/Shadow-Black analysis is fallback-only.
        # Use Shadow/Black analysis for Shadows/Blacks (face/skin exposure, black point, dynamic range)
        # and auto_tone for Highlights/Whites/Contrast.
        # Pipeline order: Exposure is decided above, THEN Highlights/Shadows/Whites/Blacks
        # are measured on the photo as that exposure renders it. Lightroom-rendered smart
        # previews already carry the photographer's edits, so they are measured as they are.
        tone_ev = 0.0 if (job.clusters or {}).get("smart_preview") else float(f.resolved_exposure or 0.0)
        corrections = auto_tone(f.preview_path, exposure_ev=tone_ev)
        f.auto_tone = corrections

        # Override Shadows/Blacks with per-image analysis (face/skin exposure, black point, dynamic range)
        try:
            from editor.technical_correction.shadow_black_predictor import ShadowBlackPredictor, ShadowBlackConfig, analyze_shadow_black
            from editor.technical_correction.raw_analysis import RawAnalysisResult, LuminanceStats
            from editor.technical_correction.semantic_masks import SemanticMasks
            from editor.technical_correction.config import ShadowBlackConfig

            # Create mock analysis from histogram (no face/skin detection available here)
            class MockLum:
                def __init__(self, y_arr):
                    self.p1 = float(np.percentile(y_arr, 1))
                    self.p5 = float(np.percentile(y_arr, 5))
                    self.p10 = float(np.percentile(y_arr, 10))
                    self.p25 = float(np.percentile(y_arr, 25))
                    self.p50 = float(np.percentile(y_arr, 50))
                    self.p75 = float(np.percentile(y_arr, 75))
                    self.p90 = float(np.percentile(y_arr, 90))
                    self.p95 = float(np.percentile(y_arr, 95))
                    self.p98 = float(np.percentile(y_arr, 98))
                    self.p99 = float(np.percentile(y_arr, 99))
                    self.mean = float(y_arr.mean())
                    self.median = float(np.median(y_arr))
                    self.std = float(y_arr.std())
                    self.min = float(y_arr.min())
                    self.max = float(y_arr.max())
                    self.dynamic_range = float(np.percentile(y_arr, 99) - np.percentile(y_arr, 1))
                    self.highlight_clip_pct = float((y_arr >= CLIP_HIGH / 255.0).mean())
                    self.near_highlight_clip_pct = float((y_arr >= 0.98).mean())
                    self.shadow_clip_pct = float((y_arr <= CLIP_LOW / 255.0).mean())
                    self.near_shadow_clip_pct = float((y_arr <= 0.08).mean())
                    self.pixel_count = y_arr.size
                    self.region_name = "global"

            from PIL import Image
            with Image.open(f.preview_path) as im:
                im.draft("L", (512, 512))
                g = im.convert("L")
                g.thumbnail((512, 512))
                from ..tone import with_exposure
                y_arr = with_exposure(np.asarray(g, dtype=np.float32), tone_ev)

            y_norm = y_arr / 255.0
            global_lum = MockLum(y_norm)
            global_lum.highlight_clip_pct = float((y_norm >= 250/255.0).mean())
            global_lum.shadow_clip_pct = float((y_norm <= 5/255.0).mean())

            raw_analysis = type('obj', (object,), {
                'global_luminance': global_lum,
                'highlight_clipping_global': float((y_norm >= 250/255.0).mean()),
                'shadow_clipping_global': float((y_norm <= 5/255.0).mean()),
                'region_luminance': {},  # No face/skin detection here
                'overall_dynamic_range': global_lum.dynamic_range,
            })()

            sb_cfg = ShadowBlackConfig()
            prediction = analyze_shadow_black(raw_analysis, SemanticMasks(), 0.0, "normal", "", ShadowBlackConfig())
            
            if prediction is not None:
                # Use analysis results with config bounds (not hardcoded)
                corrections["shadows"] = float(np.clip(prediction.shadow_amount, sb_cfg.shadows_min, sb_cfg.shadows_max))
                corrections["blacks"] = float(np.clip(prediction.black_amount, sb_cfg.blacks_min, sb_cfg.blacks_max))
        except Exception as e:
            log.debug("Shadow/Black analysis failed for %s: %s", f.preview_path, e)

        f.auto_tone = corrections

        # TARGET SEMANTICS (Phase 7 audit, proven end-to-end): every entry of
        # `pred.develop` EXCEPT temp_delta/tint_delta is trained as the ABSOLUTE
        # human Lightroom value (rec.develop straight from the catalog). For a
        # LEARNED slider the model's prediction IS the final edit — adding an
        # auto-tone/histogram correction on top double-applies against the human
        # target (e.g. human Contrast -22 + auto-tone +2 => -20, not -22).
        # Auto-tone / Shadow-Black analysis therefore serves ONLY as the fallback
        # for sliders this checkpoint never learned.
        dev = {n: float(v) for n, v in pred.absolute_sliders().items()}
        for key, correction in corrections.items():
            if key in learned:
                # Learned absolute human target — write it verbatim (safety-clamped).
                dev[key] = _clamp(dev.get(key, 0.0), -100.0, 100.0)
            else:
                # No learned opinion -> content-aware analysis stands alone.
                dev[key] = _clamp(correction, -100.0, 100.0)

        # Add resolved exposure and WB to develop (these are absolute values, not deltas).
        #
        # REAL-PHOTO VALIDATION FIX (found running the 10-image wb_x10 diagnostic): this
        # wrote keys 'temperature'/'tint', but develop_params.BY_NAME — the ONLY thing
        # build_final_develop()'s plain pass-through branch consults to map an internal
        # name to its crs:* XMP attribute — registers WB under 'temp_delta'/'tint_delta'.
        # 'exposure' happens to be registered under that exact name, so it DID reach XMP;
        # 'temperature'/'tint' matched nothing, so BY_NAME.get() returned None and both
        # were silently dropped. Every XMP-sidecar delivery (folder jobs, and any catalog
        # job that fell back to sidecars) wrote the flat default Temperature=5500/Tint=+0
        # regardless of what the resolver — V2, V4, or wb_x10 — actually computed; this
        # is exactly the "silently replaces the true white balance" failure the resolver's
        # own no-anchor comment above warns about, just reached from the writer side
        # instead of the reader side. Catalog writes (catalog_write.py) were NOT affected
        # — they read f.resolved_temp/resolved_tint directly, bypassing this dict.
        if f.resolved_exposure is not None:
            dev['exposure'] = float(f.resolved_exposure)
        if f.resolved_temp is not None:
            dev['temp_delta'] = float(f.resolved_temp)
        if f.resolved_tint is not None:
            dev['tint_delta'] = float(f.resolved_tint)

        f.develop = {n: round(float(v), 2) for n, v in dev.items()}
        # stash intermediates + layer3 measurement for the debug pass
        cam_ev = _camera_ev(f)
        f.layer3 = {
            **l3.as_debug(),
            "style_source": pred.source,
            "style_temp_delta": round(pred.temp_delta, 2),
            "style_temperature_anchor": round(as_shot_temp, 2),
            "style_tint_delta": round(pred.tint_delta, 3),
            "l3_weight": round(l3_w, 3),
            "l3_temp_delta_clamped": round(l3_temp, 2),
            "l3_tint_delta_clamped": round(l3_tint, 3),
            # Camera EV for exposure normalization debugging
            "camera_ev": round(cam_ev, 2) if cam_ev is not None else None,
            # Trained-edits Exposure path: the catalog writer re-evaluates face + histogram
            # once the final tone is known (app/wb/exposure_refine.py). AI Exposure: False.
            "exp_learned_direct": bool(getattr(f, "layer3_exp_learned_direct", False)),
            "exposure_preview_already_edited": bool((job.clusters or {}).get("smart_preview")),
            "camera_aperture": f.aperture,
            "camera_shutter": f.shutter,
            "camera_iso": f.iso,
            # --- WB debug overlay (Step 10) ---
            # The full decision trail, recorded where the dict is (re)built so it survives.
            # `wb_skip_reason` is the most useful field: "no anchor (offline)" and "low
            # confidence" look identical from outside but need opposite fixes.
            "wb_anchor_temp": round(float(as_shot_temp), 1),
            "wb_anchor_tint": round(float(as_shot_tint), 2),
            "cam_tint_residual": round(float(_camera_tint_residual(f)), 1),
            # Where this frame's anchor came from. "cluster_median" means the file carried no
            # as-shot reading and it borrowed its lighting cluster's (see _has_as_shot_reading).
            "wb_anchor_source": ("raw_neutral" if _has_as_shot_reading(f) and f.wb.temp_from_raw is not None
                                 else ("cluster_median" if getattr(f, "_wb_anchor_borrowed", False)
                                       else ("camera_as_shot" if f.wb.color_temp_as_shot is not None
                                             else "none"))),
            "light_meter": meter,
            "wb_model_source": pred.source,
            "wb_model_temp_delta": round(float(pred.temp_delta), 1),
            "wb_model_delta_clamped": round(float(eff_temp_delta), 1),
            "wb_model_tint_delta": round(float(pred.tint_delta), 2),
            "wb_model_confidence": round(float(pred.confidence), 3),
            "wb_tier": tier,
            "wb_fallback_used": fb_used,
            "wb_fallback_reason": fb_reason,
            "wb_scene": _scene_dbg[0] if _scene_dbg else None,
            "wb_scene_confidence": _scene_dbg[1] if _scene_dbg else None,
            "wb_scene_pre_temp": _scene_dbg[2] if _scene_dbg else None,
            "wb_scene_pre_tint": _scene_dbg[3] if _scene_dbg else None,
            "no_anchor_estimate": _no_anchor_dbg,
            "wb_skip_reason": (None if (has_anchor or _no_anchor_dbg is not None) else
                               "no usable camera WB metadata in the available source; "
                               "build Smart Previews or mount the drive for AI WB to run"),
        }
        if f.resolved_temp is not None:
            pool_temps.append(f.resolved_temp)

    pool_anchor = statistics.median(pool_temps) if pool_temps else 5500.0

    # --- pass 1b: per-photo tint re-centre ---
    # The model's tint prediction learned this photographer's ~constant tint bias, and applied
    # per frame it CANCELS the measured per-photo tint variation (measured: anchor std 1.5 ->
    # output std 0.6, i.e. every photo collapsed toward the same ~15). Replace the per-frame
    # model tint delta with ONE job-median offset: tint = each photo's OWN measured tint +
    # that single centring offset. The photographer's tint centre is preserved, but the
    # per-photo measured variation (the whole point) now passes through undiluted. Temperature
    # is untouched — it already varies via the model's per-frame temp delta.
    if PER_PHOTO_TINT:
        _tp = [(f._tint_anchor, f._tint_delta) for f in job.frames
               if f.resolved_tint is not None and getattr(f, "_tint_anchor", None) is not None
               and getattr(f, "_tint_delta", None) is not None
               and not getattr(f, "_tint_from_model", False)]
        if _tp:
            anchors = [a for a, _ in _tp]
            # Check if anchors have meaningful variation. If all anchors are the same
            # (e.g., all 0.0 fallback), re-centering would collapse all tints to a constant.
            # In that case, skip re-centering and keep the model's per-frame prediction.
            anchor_spread = statistics.stdev(anchors) if len(anchors) > 1 else 0.0
            if anchor_spread < 1.0:  # No meaningful variation in anchors
                # Keep model's per-frame tint prediction (already in resolved_tint)
                log.debug("Tint anchors have no variation (spread=%.2f), skipping re-centering", anchor_spread)
            else:
                # Centre on the photographer's OWN typical tint when we've learned it from their
                # catalog; otherwise fall back to where the model's per-frame tint would have
                # landed. Either way it is ONE offset, so each photo's measured tint varies.
                if _style is not None and getattr(_style, "chosen_tint_median", None) is not None:
                    target_centre = float(_style.chosen_tint_median)
                else:
                    target_centre = statistics.median([a + d for a, d in _tp])
                offset = target_centre - statistics.median(anchors)
                for f in job.frames:
                    if f.resolved_tint is None or getattr(f, "_tint_anchor", None) is None:
                        continue
                    if getattr(f, "_tint_from_model", False):
                        continue          # CONTRACT: learned absolute tint is never re-centred
                    f.resolved_tint = _clamp(f._tint_anchor + offset, -150.0, 150.0)

    # --- pass 2a-style: per-catalog photographer WB style ---
    # Apply BEFORE smoothing so the style's compression of per-photo differences
    # also gets smoothed in the cluster step. This ensures grid consistency.
    if _style is not None:
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            _pre_t = f.resolved_temp
            warmth = None
            if _style.has_warmth and getattr(f, "raw_path", None):
                warmth = _wbs.image_warmth(f.raw_path)
            new_t, new_i = _style.apply(f.resolved_temp, f.resolved_tint, warmth=warmth)
            f.resolved_temp = new_t
            if not PER_PHOTO_TINT:
                f.resolved_tint = new_i
            f.layer3["wb_style_temp_a"] = _style.temp_a
            f.layer3["wb_style_applied"] = True
            f.layer3["wb_style_warmth"] = round(warmth, 3) if warmth is not None else None
            f.layer3["wb_style_offset_k"] = round(float(f.resolved_temp - _pre_t), 1)

    # --- GLOBAL WARMTH PREFERENCE (creamy soft yellow) ---
    # Applies to ALL photos equally: indoor, outdoor, flash, mixed.
    # This is the photographer's universal "look" — consistent warmth across the shoot.
    if GLOBAL_WARMTH_K != 0 or GLOBAL_TINT != 0:
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            f.resolved_temp = _clamp(f.resolved_temp + GLOBAL_WARMTH_K, 2000.0, 12000.0)
            if GLOBAL_TINT != 0 and f.resolved_tint is not None:
                f.resolved_tint = _clamp(f.resolved_tint + GLOBAL_TINT, -150.0, 150.0)
            f.layer3["wb_global_warmth_k"] = round(GLOBAL_WARMTH_K, 1)
            f.layer3["wb_global_tint"] = round(GLOBAL_TINT, 1)

    # --- CONSISTENT WB WARMTH ACROSS ALL CAMERAS ---
    # --- pass 2: cluster-median smoothing per lighting session ---
    # Frames with no WB anchor at all (offline originals, rendered previews) are skipped
    # throughout: they carry resolved_temp = None, meaning "we have no opinion", and
    # smoothing a None into existence would put a guessed WB back on them.
    by_cluster: Dict[int, List[Frame]] = {}
    for f in job.frames:
        by_cluster.setdefault(f.cluster_id if f.cluster_id is not None else -1, []).append(f)

    # Gentle-warm mode retains the per-photo lighting measurement.
    b = 0.0 if _es_get("wb_gentle_warm") else cfg.cluster_median_blend
    for cid, members in by_cluster.items():
        anchored = [m for m in members if m.resolved_temp is not None]
        if not anchored:
            continue
        med_temp = statistics.median([m.resolved_temp for m in anchored])
        med_tint = statistics.median(
            [m.resolved_tint for m in anchored if m.resolved_tint is not None] or [0.0])
        for f in anchored:
            if getattr(f, "_temp_from_model", False):
                # A learned delta is relative to this camera's own As Shot.
                # Mixing final Kelvin across bodies/lighting destroys that target.
                continue
            if f.wb_tier == TIER_POOL:
                # POOL_ANCHOR frames lean on the global pool anchor.
                f.resolved_temp = (1 - b) * f.resolved_temp + b * pool_anchor
            else:
                f.resolved_temp = (1 - b) * f.resolved_temp + b * med_temp
                # Per-photo (or adaptive) tint was decided in pass 1 and is intentionally
                # per-frame; re-blending it to the cluster median here would erase exactly the
                # variation we kept. Temperature is still smoothed for gallery consistency.
                # Model-ABSOLUTE tints (contract) are likewise never smoothed.
                if (f.resolved_tint is not None and not adaptive_tint and not PER_PHOTO_TINT
                        and not getattr(f, "_tint_from_model", False)):
                    f.resolved_tint = (1 - b) * f.resolved_tint + b * med_tint

    # --- pass 2b: taste offsets (per-scene warmth + skin) ---
    # Applied here, AFTER smoothing, so a scene-scoped warmth never leaks across scenes via
    # the cluster/pool median. Each frame gets the warmth for ITS OWN scene (indoor vs
    # daylight, by its anchor temperature). Skipped entirely when nothing is requested.
    if warmth_k or indoor_k or outdoor_k or tint_offset or skin_wb or OUTDOOR_WARMTH_K:
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            warmth = _warmth_for(f)
            if OUTDOOR_WARMTH_K and cfg.scene_priors_enabled:
                scene_key, _ = classify_scene(_frame_exif(f))
                scene_key, _ = wb_prior_scene_for(scene_key, 1.0, _frame_exif(f))
                if scene_key in OUTDOOR_WARMTH_SCENES:
                    warmth += OUTDOOR_WARMTH_K
            skin_t = skin_i = 0.0
            if skin_wb:
                # Bounded (±200 K / ±5) nudge to pull a clearly-cast FACE back to natural.
                skin_t, skin_i, _ = layer3.skin_correction(f.preview_path or "")
            f.resolved_temp = _clamp(f.resolved_temp + warmth + skin_t, 2000.0, 12000.0)
            if f.resolved_tint is not None:
                f.resolved_tint = _clamp(f.resolved_tint + tint_offset + skin_i, -150.0, 150.0)

    # --- CAP OUTDOOR SCENES AT AS-SHOT + OUTDOOR WARMTH NUDGE ---
    # After all warmth additions (consistent warmth, outdoor warmth, skin, etc.),
    # ensure outdoor scenes don't exceed their camera's as-shot + outdoor warmth nudge.
    # The OUTDOOR_WARMTH_K is a photographer's stylistic preference for slight warmth,
    # so we allow up to as_shot + OUTDOOR_WARMTH_K, but cap excessive corrections.
    for f in job.frames:
        if f.resolved_temp is None:
            continue
        scene_key, _ = classify_scene(_frame_exif(f))
        is_outdoor = scene_key in ("daylight_direct", "daylight_overcast", "overcast", "open_shade", "flash_dominant", "golden_hour")
        if is_outdoor:
            as_shot_temp = _wb_anchor(f)
            max_allowed = as_shot_temp + OUTDOOR_WARMTH_K
            if as_shot_temp > 0 and f.resolved_temp > max_allowed:
                f.resolved_temp = max_allowed
                f.layer3["wb_outdoor_cap_applied_k"] = round(f.resolved_temp - as_shot_temp, 1)

    # --- pass 2c: FINAL VALIDATION against the photograph itself ---
    # Everything above decides WB from measurements, models and priors; none of it looks at
    # the resulting picture. This is the only stage that does. It renders the frame at As
    # Shot and at the resolved WB, scores skin, neutrals, cast and excess warmth on both,
    # and blends back toward As Shot in proportion to how much the correction actually
    # helped -- so a correction that makes the photograph worse cannot ship, and one that
    # clearly helps is kept whole. See app/wb/final_validator.py.
    #
    # Runs LAST on purpose: it must judge the number we are actually about to write, after
    # the scene prior, the style warmth, cluster smoothing and the skin nudge, not some
    # intermediate value none of them agreed on.
    if cfg.final_validation_enabled:
        reverted = 0
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            base_t, base_i = _wb_anchor(f), _tint_anchor(f)
            new_t, new_i, vinfo = final_validator.validate(
                f.preview_path or "", base_t, base_i,
                float(f.resolved_temp),
                float(f.resolved_tint) if f.resolved_tint is not None else base_i)
            if vinfo.get("validated"):
                f.layer3["wb_validation"] = vinfo
                if float(vinfo.get("revert_factor", 1.0)) < 0.999:
                    reverted += 1
                f.resolved_temp = _clamp(new_t, 2000.0, 12000.0)
                if f.resolved_tint is not None:
                    f.resolved_tint = _clamp(new_i, -150.0, 150.0)
        if reverted:
            log.info("WB validation: %d of %d frames pulled back toward as-shot",
                     reverted, len(job.frames))

    # --- pass 3: write FINAL debug values (after the last mutation) ---
    # A frame with resolved_temp None declined to set WB (offline anchor) — it MUST be
    # skipped here, not coerced: round(float(None)) is a TypeError that would 500 the whole
    # resolve on a fully-offline catalog. `wb_skip_reason` (set in pass 1) already explains it.
    skipped = 0
    for f in job.frames:
        if f.resolved_temp is None:
            skipped += 1
            continue
        as_shot_temp = _wb_anchor(f)
        if _es_get("wb_gentle_warm") and not _es_get("wb_pink_bias"):
            from .finish import gentle_warm, natural_tint
            f.layer3["wb_before_gentle_warm"] = f.resolved_temp
            f.resolved_temp = gentle_warm(f.resolved_temp, _anchor_temp(f))
            f.layer3["wb_before_natural_tint"] = f.resolved_tint
            f.resolved_tint = natural_tint(
                float(f.resolved_tint), _anchor_tint(f),
                float(f.layer3.get("l3_tint_delta_clamped", 0.0)),
                style_limit=1.0 if _es_get("wb_pink_bias") else 6.0)
            f.layer3["wb_finish"] = "gentle_warm"
            if f.layer3.get("light_meter"):
                from .light_meter import white_balance
                f.resolved_temp, f.resolved_tint, measured = white_balance(
                    f.resolved_temp, f.resolved_tint, _wb_anchor(f), _tint_anchor(f),
                    f.layer3["light_meter"])
                f.layer3["wb_neutral_meter_applied"] = measured
        pink_bias = _es_get("wb_pink_bias")
        if pink_bias:
            # Keep the validated per-photo neutral correction. The legacy
            # gentle-warm finish re-anchors both sliders to As Shot, which can
            # undo an indoor/green-light correction immediately before delivery.
            from .finish import baby_pink_tint
            if _es_get("wb_gentle_warm"):
                from .finish import gentle_warm
                # Warm the corrected WB, not the camera's original WB. A
                # reciprocal-temperature offset keeps the finish modest under
                # tungsten, daylight and shade without imposing one Kelvin.
                neutral_temp = float(f.resolved_temp)
                f.layer3["wb_before_warm_finish"] = neutral_temp
                warmed = _clamp(
                    gentle_warm(neutral_temp, neutral_temp), 2000.0, 12000.0)
                
                # For outdoor scenes, don't exceed the camera's as-shot temperature
                scene_key, _ = classify_scene(_frame_exif(f))
                is_outdoor = scene_key in ("daylight_direct", "daylight_overcast", "overcast", "open_shade", "flash_dominant", "golden_hour")
                as_shot_temp = _wb_anchor(f)
                if is_outdoor and as_shot_temp > 0:
                    warmed = min(warmed, as_shot_temp)
                
                f.resolved_temp = warmed
                f.layer3["wb_finish"] = "warm_baby_pink"
            f.layer3["wb_before_pink_bias"] = f.resolved_tint
            f.resolved_tint = baby_pink_tint(float(f.resolved_tint), pink_bias)
            f.layer3["wb_pink_bias"] = pink_bias
        f.resolved_temp = round(float(f.resolved_temp), 1)
        f.resolved_tint = round(float(f.resolved_tint), 2)
        f.develop["temp_delta"] = f.resolved_temp
        f.develop["tint_delta"] = f.resolved_tint
        f.layer3["final_resolved_temp"] = f.resolved_temp
        f.layer3["final_resolved_tint"] = f.resolved_tint
        f.layer3["final_temp_delta_from_as_shot"] = round(f.resolved_temp - as_shot_temp, 1)

    # Step 9/transparency: surface how many frames the AI WB DECLINED, so a preset's warm
    # cast is never silently kept while the photographer believes the AI ran (the exact
    # confusion behind the 4631 K screenshots). NON-FATAL: it goes in `clusters`, NOT
    # `job.errors` — the delivery poller treats any errors entry as fatal and would abort
    # the whole edit. The UI reads this as an advisory.
    wb_warn = None
    if skipped:
        wb_warn = (f"AI White Balance skipped for {skipped} of {len(job.frames)} photos — "
                   "the available sources have no usable camera WB metadata, so their "
                   "existing WB was kept. Build Smart Previews (Lightroom → Previews) or "
                   "mount the drive, then re-run.")
    job.clusters = {**job.clusters, "wb_skipped_no_anchor": skipped, "wb_warning": wb_warn}

    job.state = JobState.CULLED.value  # WB done; retouch/deliver next
    job.clusters = {**job.clusters, "wb_resolved": True}
    job.save()
    log.info("Job %s WB resolved across %d frames", job.id, len(job.frames))
    return job


def _ensure_wb_tags(job: Job) -> None:
    """Populate as-shot WB for frames missing it (import defers this slow read).

    Two sources, and the RAW one is what actually matters: LibRaw gives the neutral the
    camera shot at plus the sensor matrix, which yields BOTH temperature and tint, on any
    camera. The Canon MakerNote pass runs alongside it only as a fallback for RAWs LibRaw
    cannot open.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from ..ingest import exif

    # Repair older offline jobs as well as new imports. The former reader omitted
    # AnalogBalance, so even an existing anchor must be recalculated from its DNG.
    catalog = getattr(job, "catalog_path", None)
    if catalog and Path(catalog).is_file():
        from ..ingest.smart_preview_source import list_folder_previews
        from ..ingest.catalog_exif import exif_by_uuid
        from ..ingest.preview_decode import as_shot_temp_tint
        metadata = exif_by_uuid(Path(catalog))
        entries = {}
        for folder in {str(Path(f.raw_path).parent) for f in job.frames}:
            for item in list_folder_previews(Path(catalog), folder):
                entries[item["raw_path"]] = item
        for frame in job.frames:
            item = entries.get(frame.raw_path)
            if not item:
                continue
            record = metadata.get(item["uuid"], {})
            for key in ("camera", "lens", "iso", "shutter", "aperture", "flash"):
                if getattr(frame, key, None) is None and record.get(key) is not None:
                    setattr(frame, key, record[key])
            if not Path(frame.raw_path).is_file():
                tt = as_shot_temp_tint(item["sp_path"])
                if tt:
                    frame.wb.temp_from_raw, frame.wb.tint_from_raw = tt

    missing = [f for f in job.frames
               if f.wb.temp_from_raw is None and f.wb.color_temp_as_shot is None]
    if not missing:
        return
    # Skip files that aren't on disk (e.g. Smart Preview / offline-originals mode)
    # — there is nothing to read; those frames keep their catalog WB.
    on_disk = [f for f in missing if Path(f.raw_path).exists()]
    if not on_disk:
        return
    paths = [Path(f.raw_path) for f in on_disk]
    # Honor the app's performance tier (CULLEDIT_CULL_WORKERS) if set.
    workers = int(os.environ.get("CULLEDIT_CULL_WORKERS", min(8, max(2, (os.cpu_count() or 4)))))

    # Canon's MEASURED levels — its AWB read of the scene, needed for locked-WB shoots
    # where the as-shot value is a constant. Read in one batched exiftool pass.
    chunks = [paths[i:i + 40] for i in range(0, len(paths), 40)]
    measured: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(exif.read_wb_batch, chunks):
            measured.update(part)

    # --- the real anchor: temperature AND tint, computed from the RAW itself ---
    levels = [(measured.get(str(p.resolve())) or {}).get("rggb_levels_measured")
              for p in paths]
    # The camera's neutral WB presets, which calibrate away our tint bias (kelvin.tint_bias).
    presets = [(measured.get(str(p.resolve())) or {}).get("wb_presets") for p in paths]
    # The same presets by name, plus the body, for the camera TEMPERATURE calibration
    # (app/wb/camera_calibration.py). Nothing downstream changes: the calibration only
    # normalises the as-shot reading so every body hands the resolver a consistent number.
    named = [(measured.get(str(p.resolve())) or {}).get("wb_presets_named") for p in paths]
    makes = [(measured.get(str(p.resolve())) or {}).get("camera_make") for p in paths]
    models = [f.camera for f in on_disk]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f, raw_wb in zip(on_disk,
                             ex.map(exif.raw_white_balance, paths, levels, presets,
                                    named, makes, models)):
            if raw_wb:
                f.wb.temp_from_raw = raw_wb.get("temp_from_raw")
                f.wb.tint_from_raw = raw_wb.get("tint_from_raw")
                f.wb.temp_measured_raw = raw_wb.get("temp_measured_raw")
                f.wb.tint_measured_raw = raw_wb.get("tint_measured_raw")

    # --- fallback: Canon's own Kelvin numbers, for anything LibRaw couldn't read ---
    for f in on_disk:
        w = measured.get(str(Path(f.raw_path).resolve()))
        if w:
            f.wb.color_temp_as_shot = w.get("color_temp_as_shot")
            f.wb.color_temp_measured = w.get("color_temp_measured")
            f.wb.rggb_levels_as_shot = w.get("rggb_levels_as_shot")

    still = [f for f in on_disk if f.wb.temp_from_raw is None]
    if not still:
        return
    log.info("WB: %d/%d frames need the Canon MakerNote fallback (no tint available "
             "for those)", len(still), len(on_disk))
    fallback_paths = [Path(f.raw_path) for f in still]
    chunks = [fallback_paths[i:i + 40] for i in range(0, len(fallback_paths), 40)]
    wbmap: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(exif.read_wb_batch, chunks):
            wbmap.update(part)
    for f in still:
        w = wbmap.get(str(Path(f.raw_path).resolve()))
        if w:
            f.wb.color_temp_as_shot = w.get("color_temp_as_shot")
            f.wb.color_temp_measured = w.get("color_temp_measured")
            f.wb.rggb_levels_as_shot = w.get("rggb_levels_as_shot")


def _frame_has_face(f: Frame) -> bool:
    """Heuristic: culling recorded a non-null blink/focus verdict only when a
    face-bearing analysis ran; but to be robust we treat presence of a duplicate
    group with faces as unknown and let Layer 3 decide. Default True so the skin
    path is attempted; Layer 3 internally falls back to gray-world if no skin.
    
    Set CULLEDIT_LAYER3_FAST=1 to skip BiSeNet and use fast heuristic mask
    (much faster, slightly less accurate skin detection)."""
    import os
    if os.environ.get("CULLEDIT_LAYER3_FAST", "0") in ("1", "true", "yes", "on"):
        return False  # Skip BiSeNet, use fast heuristic mask
    return True

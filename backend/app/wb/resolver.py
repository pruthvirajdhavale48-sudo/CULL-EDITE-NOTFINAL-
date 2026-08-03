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

import logging
import os
import statistics
from typing import Dict, List

import numpy as np

from ..config import SETTINGS, WBConfig
from ..ingest.job_model import Frame, Job, JobState
from ..tone import TONE_KEYS, auto_tone
from ..training.develop_params import TARGET_NAMES
from ..training.camera import CameraMetadata
from ..training.predict import StylePredictor
from . import layer3
from .prior_clamp import apply_scene_prior
from .wb_scene_priors import SKIN_COOL_OUTDOOR as _SKIN_COOL
from .scene_classifier import classify_scene


def _frame_exif(f: Frame) -> dict:
    """EXIF for the scene classifier, from fields the pipeline already extracted."""
    return {
        "as_shot_temp_k": (f.wb.color_temp_as_shot
                           if f.wb.color_temp_as_shot is not None else f.wb.temp_from_raw),
        "iso": f.iso, "shutter": f.shutter, "aperture": f.aperture,
        "capture_time": f.capture_time, "capture_epoch": getattr(f, "capture_epoch", None),
        "flash": getattr(f, "flash", None),
    }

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
MODEL_TINT_WEIGHT = float(os.environ.get("CULLEDIT_WB_MODEL_TINT_WEIGHT", "0.8"))
# Back-compat: the old single knob still overrides BOTH when set explicitly.
_LEGACY = os.environ.get("CULLEDIT_WB_MODEL_WEIGHT")
if _LEGACY is not None:
    MODEL_TEMP_WEIGHT = MODEL_TINT_WEIGHT = float(_LEGACY)
MODEL_WEIGHT = MODEL_TEMP_WEIGHT          # kept for callers/tests that read it
LAYER3_WEIGHT = float(os.environ.get("CULLEDIT_WB_LAYER3_WEIGHT", "0"))

# Indoor anti-blue guard: cooling below the camera's reading drains the warm ambience of
# an indoor venue and renders it blue. This existed to contain a correction stack that
# was pulling against a BAD anchor; with the anchor read properly from the RAW there is
# nothing to contain, so it only bites if the dials above are turned back up.
COOL_DAMP = float(os.environ.get("CULLEDIT_WB_COOL_DAMP", "0.3"))
MAX_COOL_K = float(os.environ.get("CULLEDIT_WB_MAX_COOL_K", "300"))
# The green<->magenta anti-cast cap. Raised 10 -> 50 (2026-07-19) at the photographer's
# request ("don't set a limit on tint") — a per-photo tint should not be clipped below their
# real -20..+43 range. Still bounded so a single wild prediction can't invert the cast.
MAX_TINT_SHIFT = float(os.environ.get("CULLEDIT_WB_MAX_TINT", "50"))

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
MAX_MODEL_DELTA_K = float(os.environ.get("CULLEDIT_WB_MAX_MODEL_DELTA_K", "500"))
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
    clamped = _clamp(float(model_temp_delta), -MAX_MODEL_DELTA_K, MAX_MODEL_DELTA_K)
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
# bias. It is scoped to indoor vs outdoor (see wb_warmth_indoor / wb_warmth_outdoor), so the
# photographer can cool WARM/indoor scenes hard on a specific shoot WITHOUT touching daylight
# or their global calibration. Range raised 600 -> 1500 (2026-07): MEASURED, the photographer
# grades typical warm scenes to ~4315 K but cooled the mehendi shoot to ~2900 K — a ~1400 K
# extreme, per-shoot creative choice. A global cool wrecked their normal warm scenes (warm
# error 266 -> 1584 K), so the honest tool is a per-run cool that reaches far enough for that
# look when THEY choose it. -100 now cools an indoor scene by 1500 K.
WB_WARMTH_MAX_K = float(os.environ.get("CULLEDIT_WB_WARMTH_MAX_K", "1500"))
# Per-run tint: -100..+100 slider mapped to Lightroom tint units (green<->magenta). ±40
# covers a strong taste shift without swinging into a visible cast on its own.
WB_TINT_MAX = float(os.environ.get("CULLEDIT_WB_TINT_MAX", "40"))

# Indoor/outdoor split, by the photo's own measured temperature. Below this = a warm light
# source (tungsten/candle/warm LED) = indoor; at/above = daylight = outdoor. 4500 K sits in
# the gap between tungsten-ish artificial light and daylight, so it separates a warm
# reception from a daylight ceremony cleanly.
INDOOR_MAX_K = float(os.environ.get("CULLEDIT_WB_INDOOR_MAX_K", "4500"))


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

# Exposure normalisation limits (EV / Lightroom stops). Darkening was raised from a
# near-disabled -0.35 to -1.20 (2026-07-19): over-bright originals were staying bright while
# dark ones got lifted, leaving the gallery inconsistent. `_EXPO_DARKEN_BIAS` softens (not
# blocks) darkening so a mildly-bright frame isn't over-pulled. All env-tunable.
_EXPO_DARKEN_BIAS = float(os.environ.get("CULLEDIT_EXPO_DARKEN_BIAS", "0.65"))
_EXPO_DARKEN_MAX = float(os.environ.get("CULLEDIT_EXPO_DARKEN_MAX", "-1.2"))
_EXPO_BRIGHTEN_MAX = float(os.environ.get("CULLEDIT_EXPO_BRIGHTEN_MAX", "1.25"))
# Final clamp on the model+auto blend written to the catalog.
_EXPO_RESOLVED_MIN = float(os.environ.get("CULLEDIT_EXPO_RESOLVED_MIN", "-1.2"))
_EXPO_RESOLVED_MAX = float(os.environ.get("CULLEDIT_EXPO_RESOLVED_MAX", "2.0"))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _auto_exposure(preview_path: str, target: float = 0.45) -> float:
    """Content-aware exposure correction (EV / Lightroom stops) from the preview.

    Brings the midtones toward a proper key while softly protecting highlights and
    shadows: small speculars (candles/lights) don't block exposing the subject, but
    a genuinely bright/dark frame is not over-pushed. Used to fill in / correct the
    trained model's exposure, which is often a weak near-zero constant.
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
    key = float(np.median(lum))
    raw = float(np.log2(target / max(key, 0.02)))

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

    if raw > 0:  # brighten dark frames (protect highlights: ignore tiny speculars)
        frac_bright = float(np.mean(lum > 0.90))
        ev = raw * soft * _clamp(1.0 - frac_bright * 4.0, 0.30, 1.0)
    else:        # darken over-bright frames — protect real shadows, ignore tiny crushed pixels
        frac_dark = float(np.mean(lum < 0.05))
        ev = raw * soft * _EXPO_DARKEN_BIAS * _clamp(1.0 - frac_dark * 4.0, 0.30, 1.0)
    # Normalise both ways: lift dark frames, bring over-bright frames DOWN. Darkening used to
    # be near-disabled (-0.35 and a 0.4 bias), which left over-exposed photos untouched and
    # the gallery inconsistent; it is now a real (still protected) correction.
    return _clamp(ev * 0.9, _EXPO_DARKEN_MAX, _EXPO_BRIGHTEN_MAX)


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


def resolve_job(job: Job, cfg: WBConfig = SETTINGS.wb) -> Job:
    if not job.frames:
        job.errors.append("Cannot resolve WB: no frames")
        return job

    opts = job.options or {}

    def _slider(key, default=0.0):
        try:
            return float(opts.get(key, default) or default)
        except (TypeError, ValueError):
            return default

    # INDEPENDENT warmth for indoor vs outdoor light — each a -100..+100 taste slider mapped
    # to Kelvin. A photo is classified by its OWN measured temperature: a warm light source
    # (tungsten, candle, warm LED) reads below INDOOR_MAX_K = indoor; daylight reads above it
    # = outdoor. So the photographer can warm the reception and cool the daylight ceremony in
    # one pass. The neutral anchor is UNAFFECTED — this only offsets it per scene.
    #
    # Legacy single-slider callers (wb_warmth + wb_scene) map onto the two: the amount goes
    # to whichever scene(s) they scoped.
    in_slider = opts.get("wb_warmth_indoor")
    out_slider = opts.get("wb_warmth_outdoor")
    if in_slider is None and out_slider is None:
        legacy = _slider("wb_warmth")
        scene = str(opts.get("wb_scene", "both") or "both").lower()
        in_slider = legacy if scene in ("both", "indoor") else 0.0
        out_slider = legacy if scene in ("both", "outdoor") else 0.0
    def _warmth_k(slider) -> float:
        return WB_BIAS_K + max(-1.0, min(1.0, float(slider or 0) / 100.0)) * WB_WARMTH_MAX_K

    warmth_k_indoor = _warmth_k(in_slider)
    warmth_k_outdoor = _warmth_k(out_slider)

    def _warmth_for(temp: float) -> float:
        return warmth_k_indoor if temp < INDOOR_MAX_K else warmth_k_outdoor

    # Global TINT offset (green <-> magenta), -100..+100 slider -> Lightroom tint units.
    # Positive = magenta, negative = green. A taste dial applied to every photo, exactly
    # like warmth but on the tint axis — for when the whole shoot wants a touch more
    # magenta/green than its measured neutral.
    tint_offset = max(-1.0, min(1.0, _slider("wb_tint") / 100.0)) * WB_TINT_MAX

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
            elif job_cat and opts.get("wb_style_learn", True):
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
    learned = predictor.learned_targets()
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

    def _anchor_temp(f: Frame) -> float:
        if have_measured and f.wb.temp_measured_raw:
            return base_temp + (f.wb.temp_measured_raw - m_temp_mid)
        return _wb_anchor(f)

    def _anchor_tint(f: Frame) -> float:
        if have_measured and f.wb.tint_measured_raw is not None:
            return base_tint + (f.wb.tint_measured_raw - m_tint_mid)
        return _tint_anchor(f)

    cluster_anchor: Dict[int, float] = {
        cid: statistics.median([_anchor_temp(m) for m in members])
        for cid, members in _by_cid.items()
    }
    # Tint drifts frame to frame for the same reason temperature does (the camera's AWB
    # re-reads a scene whose colours moved), so it gets the same treatment.
    cluster_tint: Dict[int, float] = {
        cid: statistics.median([_anchor_tint(m) for m in members])
        for cid, members in _by_cid.items()
    }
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

    # --- pass 1: per-frame resolution (store intermediates, not debug yet) ---
    pool_temps: List[float] = []
    for f in job.frames:
        cid = f.cluster_id if f.cluster_id is not None else -1
        as_shot_temp = cluster_anchor.get(cid, _anchor_temp(f))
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

        # Camera metadata for a v2 (camera-aware) model. A v1 model ignores it entirely,
        # so this is a no-op on the installed model — see FeatureSchema.
        meta = CameraMetadata(model=f.camera, lens=f.lens, iso=f.iso,
                              aperture=f.aperture, focal=getattr(f, "focal", None))
        pred = predictor.predict_from_preview(f.preview_path or "", as_shot_temp,
                                              as_shot_tint, meta=meta)
        has_prediction = pred.source != "none"
        tier = _tier_for(pred.confidence, has_prediction, has_anchor)

        # Layer 3 (always run — it is required).
        has_face = bool(f.quality_score is not None and (f.blink_flag is not None))
        # We infer "has_face" from culling if available; otherwise Layer 3 will
        # still fall back to gray-world internally.
        l3 = layer3.refine(f.preview_path, has_face=_frame_has_face(f))
        # Skin drives cool outdoor: raise the Layer-3 skin cap for shade/overcast so skin can warm a
        # blue face enough (gated by CULLEDIT_WB_SKIN_COOL_OUTDOOR; matches the widened bands). Other
        # scenes keep the default 500 K cap, so indoor/daylight behaviour is unchanged.
        _l3_cap = cfg.layer3_max_temp_delta_k
        if _SKIN_COOL and cfg.scene_priors_enabled:
            _sk_cap, _ = classify_scene(_frame_exif(f))
            if _sk_cap in ("open_shade", "overcast"):
                _l3_cap = max(_l3_cap, 900.0)
        l3_temp = _clamp(l3.temp_delta, -_l3_cap, _l3_cap)
        l3_tint = _clamp(l3.tint_delta, -cfg.layer3_max_tint_delta, cfg.layer3_max_tint_delta)

        # WB correction on top of the camera's own reading. Both weights default to 0:
        # measured against the photographer's real edits, every correction we applied
        # made white balance worse than the anchor alone (see MODEL_WEIGHT above).
        #
        # The model in particular cannot help yet, and it is worth being precise about
        # why: it was trained with the as-shot anchor hard-coded to 5500 K / tint 0,
        # because nothing ever populated the real one. So what it learned as a "delta"
        # is really an absolute temperature in disguise, and adding it to a true anchor
        # double-counts the scene light. Now that `temp_from_raw` / `tint_from_raw`
        # exist, retraining would give it a real delta to learn — and then this weight
        # is worth raising.
        l3_w = LAYER3_WEIGHT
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
        temp_delta = eff_temp_delta * MODEL_TEMP_WEIGHT + l3_temp * l3_w
        tint_delta = pred.tint_delta * conf_factor * MODEL_TINT_WEIGHT + l3_tint * l3_w

        # clamp total per-frame delta
        temp_delta = _clamp(temp_delta, -cfg.max_temp_delta_k, cfg.max_temp_delta_k)
        tint_delta = _clamp(tint_delta, -cfg.max_tint_delta, cfg.max_tint_delta)

        # INDOOR ANTI-BLUE. The camera's as-shot reading already measures the venue's
        # light, so pulling Temperature far BELOW it strips the warm ambience of an
        # indoor/tungsten scene and renders everything blue (marquees, whites, skin).
        # Warming is allowed freely; cooling is damped and hard-capped.
        if temp_delta < 0:
            temp_delta = max(temp_delta * COOL_DAMP, -MAX_COOL_K)
        # Same for tint: a big green/magenta pull on warm indoor light reads as a cast.
        tint_delta = _clamp(tint_delta, -MAX_TINT_SHIFT, MAX_TINT_SHIFT)

        f.wb_tier = tier
        _scene_dbg = None
        if not has_anchor:
            # No camera neutral to anchor to — the originals are offline and we're reading
            # Lightroom's rendered previews, which carry no WB information at all.
            #
            # Leave WB ALONE. The old code fell back to a flat 5500 K here, which is not a
            # neutral default but a decision: it silently replaced the true white balance
            # of every photo in the shoot with a guess. None means "we have no opinion",
            # and the catalog write skips the WB keys entirely.
            f.resolved_temp = None
            f.resolved_tint = None
        else:
            # Resolve the NEUTRAL white balance only. The warmth + skin taste offsets are
            # applied later, in a final pass AFTER cluster smoothing — otherwise a warmed
            # indoor photo would feed the cluster/pool median and leak its warmth onto the
            # daylight photos, defeating the whole point of the Indoor/Outdoor scope.
            f.resolved_temp = _clamp(as_shot_temp + temp_delta, 2000.0, 12000.0)
            f.resolved_tint = _clamp(as_shot_tint + tint_delta, -150.0, 150.0)
            # Keep this frame's OWN measured tint and the model's tint delta, so a later pass
            # can re-centre tint on ONE offset instead of the model's per-frame delta (which
            # learned the photographer's ~constant bias and cancels the per-photo variation).
            f._tint_anchor = as_shot_tint
            f._tint_delta = tint_delta
            # SCENE-PRIOR soft-clamp — per frame, BEFORE cluster-median (pass 2), so the
            # median operates on already-sane values. Classifies the lighting scene from
            # EXIF and pulls an out-of-band prediction into that scene's plausible band.
            # Inference-time only; behind the config flag (off => byte-identical output).
            if cfg.scene_priors_enabled:
                scene_key, scene_conf = classify_scene(_frame_exif(f))
                pre_t, pre_i = f.resolved_temp, f.resolved_tint
                clamped_t, clamped_i = apply_scene_prior(
                    f.resolved_temp, f.resolved_tint, as_shot_temp, as_shot_tint,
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
        # AI exposure. The trained model carries the user's learned exposure style
        # (e.g. "brighten dark shots ~+0.9 EV"); trust it as the primary driver,
        # anchored by the content-aware auto value so it can never run to an
        # extreme. When there is NO trained model, auto-exposure drives alone.
        # (The model's variance-based `confidence` is unreliable here — near 0
        # even for a well-trained model — so we do NOT gate on it.)
        auto_ev = _auto_exposure(f.preview_path or "")
        if has_prediction:
            # Content-aware auto-exposure DRIVES; the model only nudges. Measured on real
            # photos the model's exposure is a near-constant ~+0.05 (stdev 0.06) — it
            # barely learned it — while auto correctly ranges -0.27..+1.25. The old blend
            # handed the broken model 70% of the weight, so a near-black frame that needed
            # +1.25 EV got 0.46 and mid-brightness frames got the model's flat ~0.
            # (Same story as WB and tone: the shipped model is weak, so the histogram-based
            # signal leads. Retraining is what makes the model worth more here — then raise
            # EXPOSURE_MODEL_WEIGHT.)
            model_ev = pred.exposure if pred.exposure >= 0 else pred.exposure * 0.35
            blended_ev = auto_ev * (1.0 - EXPOSURE_MODEL_WEIGHT) + model_ev * EXPOSURE_MODEL_WEIGHT
        else:
            blended_ev = auto_ev
        # Allow strong brightening for dark shots; strictly limit any darkening.
        f.resolved_exposure = round(float(_clamp(blended_ev, _EXPO_RESOLVED_MIN, _EXPO_RESOLVED_MAX)), 4)
        f.confidence = round(float(pred.confidence), 4)

        # Every other Lightroom slider the style model learned (absolute values), with
        # the per-photo tone correction folded in.
        #
        # The model gives a STYLE ("this photographer likes +12 contrast"); it cannot
        # react to the frame in front of it — and for highlights/shadows/whites it never
        # learned anything at all, so it returned a confident 0.0 for every photo and
        # every photo came out identically toned. `auto_tone` reads THIS photo's
        # histogram and says what THIS photo needs; the two are added, so the style is
        # kept and the frame is adapted to.
        corrections = auto_tone(f.preview_path)
        f.auto_tone = corrections

        dev = {n: float(v) for n, v in pred.absolute_sliders().items()}
        for key, correction in corrections.items():
            # A slider the model never learned contributes nothing — its "0.0" is an
            # absence of opinion, not a decision to leave the slider alone.
            base = dev.get(key, 0.0) if key in learned else 0.0
            dev[key] = _clamp(base + correction, -100.0, 100.0)
        f.develop = {n: round(float(v), 2) for n, v in dev.items()}
        # stash intermediates + layer3 measurement for the debug pass
        f.layer3 = {
            **l3.as_debug(),
            "style_source": pred.source,
            "style_temp_delta": round(pred.temp_delta, 2),
            "style_tint_delta": round(pred.tint_delta, 3),
            "l3_weight": round(l3_w, 3),
            "l3_temp_delta_clamped": round(l3_temp, 2),
            "l3_tint_delta_clamped": round(l3_tint, 3),
            # --- WB debug overlay (Step 10) ---
            # The full decision trail, recorded where the dict is (re)built so it survives.
            # `wb_skip_reason` is the most useful field: "no anchor (offline)" and "low
            # confidence" look identical from outside but need opposite fixes.
            "wb_anchor_temp": round(float(as_shot_temp), 1),
            "wb_anchor_tint": round(float(as_shot_tint), 2),
            "wb_anchor_source": ("raw_neutral" if f.wb.temp_from_raw is not None
                                 else ("camera_as_shot" if f.wb.color_temp_as_shot is not None
                                       else "none")),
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
            "wb_skip_reason": (None if has_anchor else
                               "no anchor — RAW original offline and no Smart Preview; "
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
               and getattr(f, "_tint_delta", None) is not None]
        if _tp:
            anchors = [a for a, _ in _tp]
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
                f.resolved_tint = _clamp(f._tint_anchor + offset, -150.0, 150.0)

    # --- pass 2: cluster-median smoothing per lighting session ---
    # Frames with no WB anchor at all (offline originals, rendered previews) are skipped
    # throughout: they carry resolved_temp = None, meaning "we have no opinion", and
    # smoothing a None into existence would put a guessed WB back on them.
    by_cluster: Dict[int, List[Frame]] = {}
    for f in job.frames:
        by_cluster.setdefault(f.cluster_id if f.cluster_id is not None else -1, []).append(f)

    b = cfg.cluster_median_blend
    for cid, members in by_cluster.items():
        anchored = [m for m in members if m.resolved_temp is not None]
        if not anchored:
            continue
        med_temp = statistics.median([m.resolved_temp for m in anchored])
        med_tint = statistics.median(
            [m.resolved_tint for m in anchored if m.resolved_tint is not None] or [0.0])
        for f in anchored:
            if f.wb_tier == TIER_POOL:
                # POOL_ANCHOR frames lean on the global pool anchor.
                f.resolved_temp = (1 - b) * f.resolved_temp + b * pool_anchor
            else:
                f.resolved_temp = (1 - b) * f.resolved_temp + b * med_temp
                # Per-photo (or adaptive) tint was decided in pass 1 and is intentionally
                # per-frame; re-blending it to the cluster median here would erase exactly the
                # variation we kept. Temperature is still smoothed for gallery consistency.
                if f.resolved_tint is not None and not adaptive_tint and not PER_PHOTO_TINT:
                    f.resolved_tint = (1 - b) * f.resolved_tint + b * med_tint

    # --- pass 2a-style: per-catalog photographer WB style ---
    # Map the resolved NEUTRAL toward how THIS photographer actually grades, learned per
    # catalog from their own edits and self-validated (held-out). Applied AFTER smoothing so
    # the true neutral drives the cluster median, but BEFORE the taste offsets so a warmth
    # slider still layers on top of the styled value. A no-op unless a usable style exists.
    if _style is not None:
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            _pre_t = f.resolved_temp
            # Scene warmth (R/B) lets the style fix warm/mixed light the neutral can't — but
            # only when the RAW is readable; absent it, apply() degrades to the neutral fit.
            warmth = None
            if _style.has_warmth and getattr(f, "raw_path", None):
                warmth = _wbs.image_warmth(f.raw_path)
            new_t, new_i = _style.apply(f.resolved_temp, f.resolved_tint, warmth=warmth)
            f.resolved_temp = new_t
            # The style's tint map fit the photographer's ~constant tint and COMPRESSES the
            # per-photo variation. With per-photo tint on, leave tint to pass 1b (each photo's
            # own measured tint + one centring offset) so the variation is not flattened again.
            if not PER_PHOTO_TINT:
                f.resolved_tint = new_i
            f.layer3["wb_style_temp_a"] = _style.temp_a
            f.layer3["wb_style_applied"] = True
            f.layer3["wb_style_warmth"] = round(warmth, 3) if warmth is not None else None
            f.layer3["wb_style_offset_k"] = round(float(f.resolved_temp - _pre_t), 1)

    # --- pass 2b: taste offsets (per-scene warmth + skin) ---
    # Applied here, AFTER smoothing, so a scene-scoped warmth never leaks across scenes via
    # the cluster/pool median. Each frame gets the warmth for ITS OWN scene (indoor vs
    # daylight, by its anchor temperature). Skipped entirely when nothing is requested.
    if warmth_k_indoor or warmth_k_outdoor or tint_offset or skin_wb:
        for f in job.frames:
            if f.resolved_temp is None:
                continue
            warmth = _warmth_for(_wb_anchor(f))
            skin_t = skin_i = 0.0
            if skin_wb:
                # Bounded (±200 K / ±5) nudge to pull a clearly-cast FACE back to natural.
                skin_t, skin_i, _ = layer3.skin_correction(f.preview_path or "")
            f.resolved_temp = _clamp(f.resolved_temp + warmth + skin_t, 2000.0, 12000.0)
            if f.resolved_tint is not None:
                f.resolved_tint = _clamp(f.resolved_tint + tint_offset + skin_i, -150.0, 150.0)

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
        f.resolved_temp = round(float(f.resolved_temp), 1)
        f.resolved_tint = round(float(f.resolved_tint), 2)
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
                   "their RAW originals are offline and have no Smart Preview, so their "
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
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f, raw_wb in zip(on_disk,
                             ex.map(exif.raw_white_balance, paths, levels, presets)):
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
    path is attempted; Layer 3 internally falls back to gray-world if no skin."""
    return True

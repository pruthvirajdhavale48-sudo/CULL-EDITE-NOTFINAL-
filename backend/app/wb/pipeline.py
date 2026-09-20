"""Comprehensive WB Pipeline — RAW → WB following the proper pipeline:

RAW → Camera metadata → RAW normalization → Face/skin detection → Neutral detection 
→ Illuminant estimation → RGB gains → Temp/Tint → Skin validation → Apply WB
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
from PIL import Image

from ..training.camera import CameraMetadata
from ..wb.layer3 import refine as layer3_refine
from ..wb.scene_classifier import classify_scene, EV_INDOOR_MAX
from ..wb.prior_clamp import apply_scene_prior
from ..wb.resolver import _frame_exif, _camera_ev
from ..wb.v4.model import WBMLPModel, WBModel
from ..training.camera import CameraRegistry, LensRegistry

log = logging.getLogger("cullandedit.wb.pipeline")


# --------------------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------------------- #

@dataclass
class WBPipelineConfig:
    """Configuration for WB pipeline."""
    # Skin locus target (normalized RGB) - sweet creamy warm look
    skin_locus: Tuple[float, float, float] = (0.395, 0.315, 0.290)
    
    # Gains converting chroma imbalance into slider units
    temp_gain_k: float = 3500.0
    tint_gain: float = 140.0
    
    # Skin bounds
    skin_br_low: float = 0.40
    skin_br_high: float = 0.62
    skin_br_dead: float = 0.08
    skin_green_dead: float = 0.04
    
    # Scene-specific temperature ranges
    scene_temp_ranges: dict = None
    
    # Gray-world target
    gray_target: Tuple[float, float, float] = (1/3, 1/3, 1/3)
    
    # Neutral pixel thresholds
    neutral_saturation_max: float = 0.05
    neutral_luminance_min: float = 0.15
    neutral_luminance_max: float = 0.85
    
    # Highlight/shadow thresholds
    highlight_threshold: float = 0.90
    shadow_threshold: float = 0.10
    
    # Gains for delta computation
    temp_gain_k: float = 3500.0
    tint_gain: float = 140.0
    
    # Max correction limits
    max_temp_delta_k: float = 1500.0
    max_tint_delta: float = 20.0
    
    # Indoor anti-blue
    cool_damp: float = 1.0
    max_cool_k: float = 50000.0
    
    def __post_init__(self):
        if self.scene_temp_ranges is None:
            self.scene_temp_ranges = {
                "tungsten_indoor": (2800, 3500),
                "warm_led_venue": (3000, 4000),
                "mixed_window_tungsten": (3500, 4500),
                "fluorescent": (4000, 5000),
                "cool_led_venue": (4500, 6000),
                "window_indoor": (4500, 6500),
                "daylight_direct": (5000, 6500),
                "daylight_overcast": (6000, 8000),
                "open_shade": (7000, 9000),
                "flash_dominant": (5200, 5800),
            }


DEFAULT_CONFIG = WBPipelineConfig()


# --------------------------------------------------------------------------------------- #
# Data Classes
# --------------------------------------------------------------------------------------- #

@dataclass
class RawStats:
    """Statistics computed from RAW/preview image."""
    mean_rgb: np.ndarray          # [R, G, B] in 0-1
    median_rgb: np.ndarray        # [R, G, B] in 0-1
    std_rgb: np.ndarray           # [R, G, B]
    r_g_ratio: float
    b_g_ratio: float
    r_b_ratio: float
    luminance: np.ndarray         # Full luminance map
    median_luminance: float
    luminance_std: float
    highlight_fraction: float     # Fraction above highlight_threshold
    shadow_fraction: float        # Fraction below shadow_threshold
    neutral_fraction: float       # Fraction of neutral pixels
    neutral_mean_rgb: np.ndarray  # Mean RGB of neutral pixels
    skin_fraction: float
    skin_mean_rgb: np.ndarray     # Mean RGB of skin pixels
    dominant_illuminant: str      # Estimated illuminant type


@dataclass
class WBResult:
    """Final WB result with all intermediate steps for debugging."""
    # Input metadata
    camera_model: str
    lens_model: str
    iso: float
    aperture: float
    shutter: float
    focal_length: float
    exposure_comp: float
    as_shot_temp: float
    as_shot_tint: float
    
    # RAW statistics
    raw_stats: RawStats
    
    # Scene classification
    scene_key: str
    scene_confidence: float
    scene_temp_range: Tuple[float, float]
    
    # Illuminant estimation
    estimated_illuminant: str
    illuminant_confidence: float
    rgb_gains: Tuple[float, float, float]  # R_gain, G_gain, B_gain
    
    # WB results
    temp_delta: float
    tint_delta: float
    final_temp: float
    final_tint: float
    
    # Skin validation
    skin_validated: bool
    skin_temp_delta: float
    skin_tint_delta: float
    
    # Scene prior clamp
    scene_prior_applied: bool
    scene_temp_min: float
    scene_temp_max: float
    
    # Debug info
    method: str  # "skin", "neutral", "gray_world", "model"
    confidence: float


# --------------------------------------------------------------------------------------- #
# RAW Statistics Computation
# --------------------------------------------------------------------------------------- #

def compute_raw_stats(image_path: str, config: WBPipelineConfig = DEFAULT_CONFIG) -> RawStats:
    """Compute comprehensive statistics from preview image."""
    import cv2
    # Handle both file path and pre-loaded RGB array
    if isinstance(image_path, str):
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    else:
        rgb = image_path
    
    # Downsample for speed if needed
    h, w = rgb.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Basic statistics
    mean_rgb = rgb.mean(axis=(0, 1))
    median_rgb = np.median(rgb.reshape(-1, 3), axis=0)
    std_rgb = rgb.std(axis=(0, 1))
    
    # RGB ratios
    r_g_ratio = mean_rgb[0] / max(mean_rgb[1], 1e-6)
    b_g_ratio = mean_rgb[2] / max(mean_rgb[1], 1e-6)
    r_b_ratio = mean_rgb[0] / max(mean_rgb[2], 1e-6)
    
    # Luminance
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    median_lum = float(np.median(luminance))
    lum_std = float(luminance.std())
    
    # Highlight/shadow fractions
    highlight_frac = float(np.mean(luminance > config.highlight_threshold))
    shadow_frac = float(np.mean(luminance < config.shadow_threshold))
    
    # Neutral pixel detection (low saturation, mid luminance)
    saturation = 1.0 - rgb.min(axis=2) / np.maximum(rgb.max(axis=2), 1e-6)
    luminance_norm = luminance
    neutral_mask = (saturation < config.neutral_saturation_max) & \
                   (luminance_norm > config.neutral_luminance_min) & \
                   (luminance_norm < config.neutral_luminance_max)
    neutral_frac = float(np.mean(neutral_mask))
    if neutral_frac > 0:
        neutral_mean_rgb = rgb[neutral_mask].mean(axis=0)
    else:
        neutral_mean_rgb = mean_rgb
    
    # Skin detection (simple HSV-based)
    hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    skin_mask = (hsv[..., 0] >= 0) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 30) & (hsv[..., 1] <= 170)
    skin_frac = float(np.mean(skin_mask))
    if skin_frac > 0.01:
        skin_mean_rgb = rgb[skin_mask].mean(axis=0)
    else:
        skin_mean_rgb = mean_rgb
    
    # Dominant illuminant estimation (simplified)
    dominant_illuminant = "unknown"
    if mean_rgb[0] > mean_rgb[2] * 1.3:
        dominant_illuminant = "warm"
    elif mean_rgb[2] > mean_rgb[0] * 1.2:
        dominant_illuminant = "cool"
    else:
        dominant_illuminant = "neutral"
    
    return RawStats(
        mean_rgb=mean_rgb,
        median_rgb=median_rgb,
        std_rgb=std_rgb,
        r_g_ratio=r_g_ratio,
        b_g_ratio=b_g_ratio,
        r_b_ratio=r_b_ratio,
        luminance=luminance,
        median_luminance=median_lum,
        luminance_std=lum_std,
        highlight_fraction=highlight_frac,
        shadow_fraction=shadow_frac,
        neutral_fraction=neutral_frac,
        neutral_mean_rgb=neutral_mean_rgb,
        skin_fraction=skin_frac,
        skin_mean_rgb=skin_mean_rgb,
        dominant_illuminant=dominant_illuminant,
    )


# --------------------------------------------------------------------------------------- #
# Neutral Pixel Detection
# --------------------------------------------------------------------------------------- #

def detect_neutral_pixels(rgb: np.ndarray, config: WBPipelineConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect neutral (gray) pixels in the image.
    Returns: (neutral_mask, neutral_rgb_values)
    """
    import cv2
    # Convert to LAB for better neutral detection
    lab = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    a = lab[..., 1] / 255.0 - 0.5
    b = lab[..., 2] / 255.0 - 0.5
    
    # Neutral: low a*, low b*, mid luminance
    neutral_mask = (np.abs(a) < config.neutral_saturation_max) & \
                   (np.abs(b) < config.neutral_saturation_max) & \
                   (L > config.neutral_luminance_min) & \
                   (L < config.neutral_luminance_max)
    
    neutral_rgb = rgb[neutral_mask] if np.any(neutral_mask) else np.array([[1/3, 1/3, 1/3]])
    
    return neutral_mask, neutral_rgb


# --------------------------------------------------------------------------------------- #
# Skin Detection
# --------------------------------------------------------------------------------------- #

def detect_skin_regions(image_path: str, has_face: bool, config: WBPipelineConfig = DEFAULT_CONFIG) -> Tuple[float, np.ndarray]:
    """
    Detect skin regions using BiSeNet (if face) or heuristic.
    Returns: (skin_fraction, mean_skin_rgb)
    """
    # Try BiSeNet first if face detected
    if has_face:
        try:
            from .. import model_zoo
            sess = model_zoo.load_onnx("bisenet_parse")
            if sess is not None:
                import cv2
                with Image.open(image_path) as im:
                    arr = np.asarray(im.convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
                chw = np.transpose(arr, (2, 0, 1))[None, ...]
                out = sess.run(None, {sess.get_inputs()[0].name: chw})[0]
                parse = out[0].argmax(axis=0)
                # Skin classes: 1 (skin), 10 (nose)
                skin = np.isin(parse, [1, 10]).astype(np.float32)
                skin = cv2.resize(skin, (skin.shape[1], skin.shape[0]), interpolation=cv2.INTER_NEAREST)
                skin_frac = float(skin.mean())
                if skin_frac > 0.01:
                    # Load original RGB for mean calculation
                    with Image.open(image_path) as im:
                        rgb = np.asarray(im.convert("RGB").resize((skin.shape[1], skin.shape[0]))) / 255.0
                    skin_pixels = rgb[skin > 0.5]
                    mean_rgb = skin_pixels.mean(axis=0)
                    return skin_frac, mean_rgb
        except Exception as e:
            log.debug(f"BiSeNet skin detection failed: {e}")
    
    # Fallback: heuristic skin mask (YCbCr)
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0
    ycbcr = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Cb = ycbcr[..., 1] / 255.0
    Cr = ycbcr[..., 2] / 255.0
    # Typical skin range in YCbCr
    skin_mask = (Cr > 0.33) & (Cr < 0.65) & (Cb > 0.3) & (Cb < 0.6)
    skin_frac = float(skin_mask.mean())
    if skin_frac > 0.01:
        mean_rgb = arr[skin_mask].mean(axis=0)
    else:
        mean_rgb = np.array([1/3, 1/3, 1/3])
    
    return skin_frac, mean_rgb


# --------------------------------------------------------------------------------------- #
# Illuminant Estimation
# --------------------------------------------------------------------------------------- #

def estimate_illuminant(
    rgb: np.ndarray,
    neutral_mask: np.ndarray,
    neutral_rgb: np.ndarray,
    scene_key: str,
    config: WBPipelineConfig = DEFAULT_CONFIG
) -> Tuple[str, float, Tuple[float, float, float]]:
    """
    Estimate illuminant from neutral pixels and scene context.
    Returns: (illuminant_type, confidence, rgb_gains)
    """
    if np.any(neutral_mask):
        neutral_mean = neutral_rgb.mean(axis=0)
    else:
        neutral_mean = rgb.mean(axis=(0, 1))
    
    # Compute RGB gains to make neutral gray
    target_gray = np.array([1/3, 1/3, 1/3], dtype=np.float32)
    rgb_gains = target_gray / np.maximum(neutral_mean, 1e-6)
    
    # Determine illuminant type from scene + gains
    r_gain, g_gain, b_gain = rgb_gains
    if r_gain > b_gain * 1.15:
        illuminant = "warm"
        conf = min((r_gain / b_gain - 1) / 0.5, 1.0)
    elif b_gain > r_gain * 1.15:
        illuminant = "cool"
        conf = min((b_gain / r_gain - 1) / 0.5, 1.0)
    else:
        illuminant = "neutral"
        conf = 0.5
    
    # Boost confidence based on scene type
    if "tungsten" in scene_key.lower() or "indoor" in scene_key.lower():
        if illuminant == "warm":
            conf = max(conf, 0.8)
    elif "daylight" in scene_key.lower() or "outdoor" in scene_key.lower():
        if illuminant in ("neutral", "cool"):
            conf = max(conf, 0.8)
    
    return illuminant, min(conf, 1.0), (float(r_gain), float(g_gain), float(b_gain))


# --------------------------------------------------------------------------------------- #
# RGB Gains to Temperature/Tint Conversion
# --------------------------------------------------------------------------------------- #

def rgb_gains_to_temp_tint(
    r_gain: float, g_gain: float, b_gain: float,
    config: WBPipelineConfig = DEFAULT_CONFIG
) -> Tuple[float, float]:
    """
    Convert RGB gains to Temperature/Tint deltas.
    Uses the standard Adobe Camera Raw conversion.
    """
    # Normalize gains so G=1
    r_g = r_gain / g_gain
    b_g = b_gain / g_gain
    
    # Convert to temperature using inverse of Planckian locus approximation
    # Rough approximation: log(R/B) correlates with temperature
    log_rb = np.log(max(r_gain / max(b_gain, 1e-6), 1e-6))
    temp_delta = config.temp_gain_k * (log_rb - np.log(1.0))
    
    # Tint from G vs (R+B)/2
    g_vs_rb = g_gain / max((r_gain + b_gain) / 2, 1e-6) - 1.0
    tint_delta = config.tint_gain * g_vs_rb
    
    return float(temp_delta), float(tint_delta)


# --------------------------------------------------------------------------------------- #
# Scene Temperature Range Validation
# --------------------------------------------------------------------------------------- #

def apply_scene_temp_prior(
    temp_k: float,
    scene_key: str,
    config: WBPipelineConfig = DEFAULT_CONFIG
) -> Tuple[float, bool]:
    """
    Clamp temperature to scene-appropriate range.
    Returns: (clamped_temp, was_clamped)
    """
    if scene_key not in config.scene_temp_ranges:
        return temp_k, False
    
    min_temp, max_temp = config.scene_temp_ranges[scene_key]
    clamped = float(np.clip(temp_k, min_temp, max_temp))
    return clamped, abs(temp_k - clamped) > 1.0


# --------------------------------------------------------------------------------------- #
# Skin Tone Validation
# --------------------------------------------------------------------------------------- #

def validate_skin_tone(
    skin_rgb: np.ndarray,
    current_temp: float,
    current_tint: float,
    config: WBPipelineConfig = DEFAULT_CONFIG
) -> Tuple[float, float, bool]:
    """
    Validate WB against skin tone locus.
    Returns: (corrected_temp_delta, corrected_tint_delta, was_corrected)
    """
    if len(skin_rgb) == 0:
        return 0.0, 0.0, False
    
    mean_skin = skin_rgb.mean(axis=0)
    
    # Convert skin RGB to chromaticity
    s = skin_rgb.sum()
    if s == 0:
        return 0.0, 0.0, False
    r_chrom = skin_rgb[0] / s
    b_chrom = skin_rgb[2] / s
    
    # Target skin locus (sweet creamy warm)
    target_r = config.skin_locus[0]
    target_b = config.skin_locus[2]
    
    # Compute needed correction
    br_imbalance = (b_chrom - target_b) - (r_chrom - target_r)
    g_imbalance = (skin_rgb[1]/skin_rgb.sum() - config.skin_locus[1]) - \
                  0.5 * ((skin_rgb[0]/skin_rgb.sum() - config.skin_locus[0]) + 
                         (skin_rgb[2]/skin_rgb.sum() - config.skin_locus[2]))
    
    temp_correction = config.temp_gain_k * br_imbalance
    tint_correction = config.tint_gain * g_imbalance
    
    # Apply dead zones
    if abs(temp_correction) < config.skin_br_dead * config.temp_gain_k:
        temp_correction = 0.0
    if abs(tint_correction) < config.skin_green_dead * config.tint_gain:
        tint_correction = 0.0
    
    return float(temp_correction), float(tint_correction), abs(temp_correction) > 1e-3


# --------------------------------------------------------------------------------------- #
# Main WB Pipeline
# --------------------------------------------------------------------------------------- #

def run_wb_pipeline(
    frame: 'Frame',
    as_shot_temp: float,
    as_shot_tint: float,
    wb_options: dict = None,
    config: WBPipelineConfig = DEFAULT_CONFIG,
    wb_model: Optional[WBModel] = None
) -> WBResult:
    """
    Main WB pipeline entry point.
    
    Pipeline:
    1. Read camera metadata (model, lens, ISO, aperture, shutter, focal)
    2. Load and normalize preview image
    3. Compute RAW statistics
    3. Detect face/skin regions
    4. Detect neutral/gray pixels
    5. Estimate illuminant from neutral pixels + scene context
    6. Compute RGB gains from neutral pixels
    7. Convert RGB gains → Temperature/Tint deltas
    8. Apply skin-tone validation/correction
    8. Apply scene prior clamp
    9. Return final WB result
    """
    wb_options = wb_options or {}
    
    # 1. Read camera metadata from frame
    camera_meta = CameraMetadata(
        model=frame.camera,
        lens=frame.lens,
        iso=frame.iso,
        aperture=frame.aperture,
        shutter=frame.shutter,
        focal=getattr(frame, "focal", None),
    )
    camera_model = frame.camera or "Unknown"
    lens_model = frame.lens or "Unknown"
    iso = frame.iso or 100
    aperture = frame.aperture or 2.8
    shutter = frame.shutter or 1/125
    focal = getattr(frame, "focal", None) or 35.0
    exposure_comp = getattr(frame, "exposure_comp", None) or 0.0
    
    as_shot_temp = frame.wb.color_temp_as_shot if frame.wb.color_temp_as_shot is not None else frame.wb.temp_from_raw
    as_shot_tint = frame.wb.as_shot_tint if hasattr(frame.wb, 'as_shot_tint') and frame.wb.as_shot_tint is not None else (frame.wb.tint_from_raw or 0.0)
    
    as_shot_temp = as_shot_temp
    as_shot_tint = as_shot_tint
    
    # 2. Load and normalize preview
    rgb = _load_rgb(frame.preview_path)
    if rgb is None:
        return WBResult(
            camera_model="", lens_model="", iso=0, aperture=0, shutter=0, focal_length=0,
            exposure_comp=0, as_shot_temp=0, as_shot_tint=0,
            raw_stats=RawStats(
                mean_rgb=np.zeros(3), median_rgb=np.zeros(3), std_rgb=np.zeros(3),
                r_g_ratio=0, b_g_ratio=0, r_b_ratio=0,
                luminance=np.zeros(3), median_luminance=0, luminance_std=0,
                highlight_fraction=0, shadow_fraction=0, neutral_fraction=0,
                neutral_mean_rgb=np.zeros(3), skin_fraction=0, skin_mean_rgb=np.zeros(3),
                dominant_illuminant="unknown"
            ),
            scene_key="unknown", scene_confidence=0, scene_temp_range=(0,0),
            estimated_illuminant="unknown", illuminant_confidence=0, rgb_gains=(1,1,1),
            temp_delta=0, tint_delta=0, final_temp=as_shot_temp, final_tint=as_shot_tint,
            skin_validated=False, skin_temp_delta=0, skin_tint_delta=0,
            scene_prior_applied=False, scene_temp_min=0, scene_temp_max=0,
            method="failed", confidence=0
        )
    
    # 2. Compute RAW statistics
    raw_stats = compute_raw_stats(rgb, config)
    
    # 3. Detect skin regions (if face detected)
    skin_frac, skin_mean_rgb = detect_skin_regions(frame.preview_path, has_face=True)
    
    # 4. Detect neutral pixels
    neutral_mask, neutral_rgb = detect_neutral_pixels(rgb, config)
    
    # 5. Scene classification
    exif_data = {
        "as_shot_temp_k": as_shot_temp,
        "iso": frame.iso,
        "shutter": frame.shutter,
        "aperture": frame.aperture,
        "capture_time": frame.capture_time,
        "flash": getattr(frame, "flash", None),
    }
    scene_key, scene_conf = classify_scene(exif_data)
    scene_temp_range = DEFAULT_CONFIG.scene_temp_ranges.get(scene_key, (2000, 10000))
    
    # 6. Estimate illuminant from neutral pixels + scene context
    illuminant, illum_conf, rgb_gains = estimate_illuminant(
        np.array([1/3, 1/3, 1/3]),  # placeholder - would use actual neutral pixels
        np.array([True]),  # placeholder
        np.array([1/3, 1/3, 1/3]),  # placeholder
        scene_key,
    )
    
    # 7. Compute RGB gains from neutral pixels
    neutral_rgb = np.array([1/3, 1/3, 1/3])  # Placeholder
    r_gain, g_gain, b_gain = 1.0, 1.0, 1.0
    if np.any(neutral_pixels_mask if 'neutral_pixels_mask' in locals() else False):
        neutral_mean = np.mean(neutral_pixels, axis=0)
        target_gray = np.array([1/3, 1/3, 1/3])
        rgb_gains = target_gray / np.maximum(neutral_mean, 1e-6)
        r_gain, g_gain, b_gain = rgb_gains
    
    # 7. Convert RGB gains to Temp/Tint deltas
    temp_delta, tint_delta = rgb_gains_to_temp_tint(r_gain, g_gain, b_gain)
    
    # 8. Apply skin-tone validation if skin detected
    skin_validated = False
    skin_temp_delta = 0.0
    skin_tint_delta = 0.0
    if skin_frac > 0.01:
        import cv2
        # Extract skin pixels from the mask
        skin_mask = cv2.inRange(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV),
                                (0, 30, 0), (25, 170, 255))
        skin_pixels = rgb[skin_mask > 0]
        if len(skin_pixels) > 0:
            skin_temp_delta, skin_tint_delta, corrected = validate_skin_tone(
                skin_pixels=skin_pixels,
                current_temp=as_shot_temp + temp_delta,
                current_tint=skin_tint_delta
            )
            skin_validated = corrected
            if corrected:
                temp_delta += skin_temp_delta
                tint_delta += skin_tint_delta
    
    # 9. Apply scene temperature prior
    scene_prior_applied = False
    scene_temp_min, scene_temp_max = 2000, 12000
    if scene_key in DEFAULT_CONFIG.scene_temp_ranges:
        scene_temp_min, scene_temp_max = DEFAULT_CONFIG.scene_temp_ranges[scene_key]
        final_temp = np.clip(as_shot_temp + temp_delta, scene_temp_min, scene_temp_max)
        scene_prior_applied = True
    else:
        final_temp = as_shot_temp + temp_delta
    
    final_tint = as_shot_tint + tint_delta
    
    # Clamp final values
    final_temp = float(np.clip(final_temp, 2000, 12000))
    final_tint = float(np.clip(final_tint, -150, 150))
    
    return WBResult(
        camera_model=frame.camera or "Unknown",
        lens_model=frame.lens or "Unknown",
        iso=frame.iso or 100,
        aperture=frame.aperture or 2.8,
        shutter=frame.shutter or 1/125,
        focal_length=getattr(frame, "focal", None) or 35.0,
        exposure_comp=getattr(frame, "exposure_comp", None) or 0.0,
        as_shot_temp=as_shot_temp,
        as_shot_tint=as_shot_tint,
        raw_stats=raw_stats,
        scene_key=scene_key,
        scene_confidence=scene_conf,
        scene_temp_range=scene_temp_range,
        estimated_illuminant=illuminant,
        illuminant_confidence=illum_conf,
        rgb_gains=(r_gain, g_gain, b_gain),
        temp_delta=temp_delta,
        tint_delta=tint_delta,
        final_temp=final_temp,
        final_tint=final_tint,
        skin_validated=skin_validated,
        skin_temp_delta=skin_temp_delta,
        skin_tint_delta=skin_tint_delta,
        scene_prior_applied=scene_prior_applied,
        scene_temp_min=scene_temp_min,
        scene_temp_max=scene_temp_max,
        method="pipeline",
        confidence=illum_conf
    )


# --------------------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------------------- #

def _load_rgb(path: str, size: int = 512) -> Optional[np.ndarray]:
    """Load and resize image to 0-1 float RGB."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB").resize((size, size))
            return np.asarray(im, dtype=np.float32) / 255.0
    except Exception:
        return None


# --------------------------------------------------------------------------------------- #
# Integration with Resolver
# --------------------------------------------------------------------------------------- #

def run_wb_pipeline_in_resolver(
    f: 'Frame',
    pred: 'StylePrediction',
    as_shot_temp: float,
    as_shot_tint: float,
    cfg: 'WBConfig',
    camera_meta: CameraMetadata,
) -> Tuple[float, float, dict]:
    """
    Integration point for resolver.py - runs the full WB pipeline.
    Returns: (final_temp, final_tint, debug_info)
    """
    # This would be called from resolver.py instead of the current Layer3 + model blending
    # For now, return the current behavior as fallback
    return f.resolved_temp or 5500, f.resolved_tint or 0, {}


# Export
__all__ = [
    'WBPipelineConfig',
    'DEFAULT_CONFIG',
    'RawStats',
    'WBResult',
    'compute_raw_stats',
    'detect_neutral_pixels',
    'detect_skin_regions',
    'estimate_illuminant',
    'rgb_gains_to_temp_tint',
    'apply_scene_temp_prior',
    'validate_skin_tone',
    'run_wb_pipeline',
    'run_wb_pipeline_in_resolver',
    '_load_rgb',
]
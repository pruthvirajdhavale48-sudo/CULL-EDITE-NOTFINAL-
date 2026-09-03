"""Canonical Lightroom develop parameters the style model learns & writes.

Imagen/Aftershoot don't just predict a couple of sliders — they learn the whole
develop recipe. This module is the single source of truth for the parameter set:
its internal name, the Camera-Raw (`crs:`) XMP key, how to format the value, and
whether it is a WB delta-from-as-shot (temp/tint) vs an absolute value.

Adding a parameter here flows through parsing (lrcat), training (dataset/train),
prediction (predict), and delivery (xmp) automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class DevelopParam:
    name: str        # internal target name
    crs: str         # Camera Raw XMP key (crs:<crs>)
    fmt: str         # 'exposure' | 'temp' | 'tint' | 'int_signed' | 'int'
    group: str
    delta: bool = False   # WB temp/tint are learned as a delta from as-shot


# Order matters: the first three (temp_delta, tint_delta, exposure) are kept
# first so existing WB/exposure tests and the resolver keep stable indices.
PARAMS: List[DevelopParam] = [
    # --- White balance (delta-from-as-shot) ---
    DevelopParam("temp_delta", "Temperature", "temp", "wb", delta=True),
    DevelopParam("tint_delta", "Tint", "tint", "wb", delta=True),
    # --- Tone ---
    DevelopParam("exposure", "Exposure2012", "exposure", "tone"),
    DevelopParam("contrast", "Contrast2012", "int_signed", "tone"),
    DevelopParam("highlights", "Highlights2012", "int_signed", "tone"),
    DevelopParam("shadows", "Shadows2012", "int_signed", "tone"),
    DevelopParam("whites", "Whites2012", "int_signed", "tone"),
    DevelopParam("blacks", "Blacks2012", "int_signed", "tone"),
    # --- Presence ---
    DevelopParam("texture", "Texture", "int_signed", "presence"),
    DevelopParam("clarity", "Clarity2012", "int_signed", "presence"),
    DevelopParam("dehaze", "Dehaze", "int_signed", "presence"),
    DevelopParam("vibrance", "Vibrance", "int_signed", "presence"),
    DevelopParam("saturation", "Saturation", "int_signed", "presence"),
    # --- Parametric tone curve ---
    DevelopParam("param_shadows", "ParametricShadows", "int_signed", "curve"),
    DevelopParam("param_darks", "ParametricDarks", "int_signed", "curve"),
    DevelopParam("param_lights", "ParametricLights", "int_signed", "curve"),
    DevelopParam("param_highlights", "ParametricHighlights", "int_signed", "curve"),
    # --- Camera calibration ---
    DevelopParam("shadow_tint", "ShadowTint", "int_signed", "calibration"),
    DevelopParam("red_hue", "RedHue", "int_signed", "calibration"),
    DevelopParam("red_sat", "RedSaturation", "int_signed", "calibration"),
    DevelopParam("green_hue", "GreenHue", "int_signed", "calibration"),
    DevelopParam("green_sat", "GreenSaturation", "int_signed", "calibration"),
    DevelopParam("blue_hue", "BlueHue", "int_signed", "calibration"),
    DevelopParam("blue_sat", "BlueSaturation", "int_signed", "calibration"),
    # --- HSL / Color Mixer: 8 colors x (Hue, Saturation, Luminance) ---
    DevelopParam("hsl_hue_red", "HueAdjustmentRed", "int_signed", "hsl"),
    DevelopParam("hsl_hue_orange", "HueAdjustmentOrange", "int_signed", "hsl"),
    DevelopParam("hsl_hue_yellow", "HueAdjustmentYellow", "int_signed", "hsl"),
    DevelopParam("hsl_hue_green", "HueAdjustmentGreen", "int_signed", "hsl"),
    DevelopParam("hsl_hue_aqua", "HueAdjustmentAqua", "int_signed", "hsl"),
    DevelopParam("hsl_hue_blue", "HueAdjustmentBlue", "int_signed", "hsl"),
    DevelopParam("hsl_hue_purple", "HueAdjustmentPurple", "int_signed", "hsl"),
    DevelopParam("hsl_hue_magenta", "HueAdjustmentMagenta", "int_signed", "hsl"),
    DevelopParam("hsl_sat_red", "SaturationAdjustmentRed", "int_signed", "hsl"),
    DevelopParam("hsl_sat_orange", "SaturationAdjustmentOrange", "int_signed", "hsl"),
    DevelopParam("hsl_sat_yellow", "SaturationAdjustmentYellow", "int_signed", "hsl"),
    DevelopParam("hsl_sat_green", "SaturationAdjustmentGreen", "int_signed", "hsl"),
    DevelopParam("hsl_sat_aqua", "SaturationAdjustmentAqua", "int_signed", "hsl"),
    DevelopParam("hsl_sat_blue", "SaturationAdjustmentBlue", "int_signed", "hsl"),
    DevelopParam("hsl_sat_purple", "SaturationAdjustmentPurple", "int_signed", "hsl"),
    DevelopParam("hsl_sat_magenta", "SaturationAdjustmentMagenta", "int_signed", "hsl"),
    DevelopParam("hsl_lum_red", "LuminanceAdjustmentRed", "int_signed", "hsl"),
    DevelopParam("hsl_lum_orange", "LuminanceAdjustmentOrange", "int_signed", "hsl"),
    DevelopParam("hsl_lum_yellow", "LuminanceAdjustmentYellow", "int_signed", "hsl"),
    DevelopParam("hsl_lum_green", "LuminanceAdjustmentGreen", "int_signed", "hsl"),
    DevelopParam("hsl_lum_aqua", "LuminanceAdjustmentAqua", "int_signed", "hsl"),
    DevelopParam("hsl_lum_blue", "LuminanceAdjustmentBlue", "int_signed", "hsl"),
    DevelopParam("hsl_lum_purple", "LuminanceAdjustmentPurple", "int_signed", "hsl"),
    DevelopParam("hsl_lum_magenta", "LuminanceAdjustmentMagenta", "int_signed", "hsl"),
    # --- Split toning / Colour grading -------------------------------------------
    # Added 2026-07-17 because the app was writing NONE of it while the photographer
    # uses it on 99.3% of their photos. Measured across all three training catalogs
    # (24,000 photos) it is a CONSTANT: shadow hue 47 / sat 15, highlight hue 34 /
    # sat 0, balance 40 — i.e. their signature grade, applied to everything.
    #
    # A constant is exactly what a ridge handles best: the weights go to ~0 and the
    # BIAS carries the value, so the model reproduces the look on every photo without
    # pretending to predict it per-frame. Learning it beats hardcoding it — if they
    # change their grade, a retrain follows them; a hardcoded 47 would not.
    #
    # Lightroom's Color Grading panel writes these same SplitToning* keys for the
    # shadow/highlight wheels, so this is forward-compatible with modern LrC.
    DevelopParam("split_shadow_hue", "SplitToningShadowHue", "int", "split"),
    DevelopParam("split_shadow_sat", "SplitToningShadowSaturation", "int", "split"),
    DevelopParam("split_highlight_hue", "SplitToningHighlightHue", "int", "split"),
    DevelopParam("split_highlight_sat", "SplitToningHighlightSaturation", "int", "split"),
    DevelopParam("split_balance", "SplitToningBalance", "int_signed", "split"),
]

# Training target order (WB as delta). Everything the numpy/ViT model regresses.
TARGET_NAMES: List[str] = [p.name for p in PARAMS]
BY_NAME = {p.name: p for p in PARAMS}
BY_CRS = {p.crs: p for p in PARAMS}


def ui_group(param: DevelopParam) -> str:
    """Coarse group used by the Edit-options UI toggles."""
    if param.name in ("temp_delta", "tint_delta"):
        return "wb"
    if param.name == "exposure":
        return "exposure"
    if param.group in ("calibration", "hsl", "split"):
        return "color"
    if param.group in ("tone", "curve"):
        return "tone"
    return "presence"


# All UI-facing adjustment groups (order = display order).
UI_GROUPS = ["wb", "exposure", "tone", "presence", "color", "crop"]

# The sliders a photographer expects to switch on and off ONE AT A TIME. Everything in
# `tone` used to live behind a single toggle, so "keep the AI's shadows but leave my
# highlights alone" was not expressible — the only choice was all five or none.
INDIVIDUAL_TOGGLES = ["temp_delta", "tint_delta", "exposure", "contrast",
                      "highlights", "shadows", "whites", "blacks"]

TOGGLE_LABELS = {
    "wb": "White Balance", "temp_delta": "Temperature", "tint_delta": "Tint",
    "exposure": "Exposure", "contrast": "Contrast", "highlights": "Highlights",
    "shadows": "Shadows", "whites": "Whites", "blacks": "Blacks",
    "tone": "Tone", "presence": "Presence", "color": "Colour", "crop": "Crop",
}


def slider_enabled(param, enabled) -> bool:
    """Is this slider switched on, given the caller's toggle set?

    `enabled` may name GROUPS ("tone"), individual SLIDERS ("highlights"), or a mix.
    A slider is on when its own name is listed OR its group is listed, which makes the
    rule monotonic — adding a name can only ever turn something on — and leaves every
    existing group-only caller behaving exactly as before.

    `enabled is None` means "apply everything", the long-standing default.
    """
    if enabled is None:
        return True
    if param.name in enabled:
        return True
    if param.name in ("temp_delta", "tint_delta") and "wb" in enabled:
        return True
    return ui_group(param) in enabled

# Params written to XMP from the per-frame `develop` dict (i.e. NOT the three WB/
# exposure values the resolver owns).
ABSOLUTE_PARAMS = [p for p in PARAMS if p.name not in ("temp_delta", "tint_delta", "exposure")]


def format_param(param: DevelopParam, value: float) -> str:
    if param.fmt == "exposure":
        return f"{value:+.2f}"            # INVARIANT: signed, two decimals
    if param.fmt == "temp":
        return f"{int(round(value))}"
    if param.fmt in ("tint", "int_signed"):
        return f"{int(round(value)):+d}"
    return f"{int(round(value))}"

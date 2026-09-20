"""XMP sidecar writer — THE contract with Lightroom Classic.

INVARIANTS (violating any is a shipped bug; each is asserted by tests):
  1. crs:WhiteBalance="Custom" ALWAYS ("As Shot" silently discards Temp/Tint).
  2. Exposure formatted exactly as f"{ev:+.2f}" (signed, two decimals).
  3. Sidecars chmod 444 after writing.
  4. One sidecar per RAW, same basename, written BEFORE import.
  5. Crop written as Camera Raw crop tags, with EXIF orientation handled.
  6. (report.py) a per-job debug JSON of every frame's tier/deltas/Layer 3/bucket.
  7. Categorisation keywords ride in THIS write. They are additive metadata: they never
     change a bucket, a rating or a colour label, and they add no second write pass and
     no chmod 644 to append.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Optional, Dict

from ..config import SETTINGS
from ..ingest.job_model import Frame
from ..training.develop_params import (BY_CRS, BY_NAME, PARAMS, UI_GROUPS,
                                       format_param, slider_enabled, ui_group)
from editor.features.preset_vector import apply_preset_to_deltas

XMP_TEMPLATE = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{xmptk}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
   <rdf:Description rdf:about=""
     xmlns:xmp="http://ns.adobe.com/xap/1.0/"
     xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
     xmlns:dc="http://purl.org/dc/elements/1.1/"
     xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
     crs:Version="15.4"
     crs:HasSettings="True"
     crs:ProcessVersion="15.4"
{attrs}   crs:AlreadyApplied="False">
{elements}  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""

# crs settings CullAndEdit controls itself — never copied verbatim from a preset.
_CONTROLLED = {
    "Version", "ProcessVersion", "HasSettings", "AlreadyApplied", "RawFileName",
    "WhiteBalance", "Temperature", "Tint", "Exposure2012", "CameraProfile",
}

# Preset/profile IDENTITY metadata. A profile-style .xmp preset carries these to
# describe *itself* as a preset; if copied into a PHOTO sidecar they make
# Lightroom read the file as a stubbed preset reference (crs:Stubbed="true" +
# crs:Name + crs:PresetType) and IGNORE every develop slider. Strip them so only
# the actual develop recipe (basic, HSL, curves, grading, calibration, Look)
# reaches the photo. Applies to both attributes and child elements by local name.
_PRESET_META = {
    "Name", "ShortName", "SortName", "Group", "Description",
    "PresetType", "Cluster", "UUID", "Amount", "Stubbed",
    "Copyright", "ContactInfo", "CameraModelRestriction",
    "SupportsAmount", "SupportsAmount2", "SupportsColor", "SupportsMonochrome",
    "SupportsHighDynamicRange", "SupportsNormalDynamicRange",
    "SupportsSceneReferred", "SupportsOutputReferred",
    "RequiresRGBTables", "ShowInPresets", "ShowInQuickActions",
}


def _esc(v: str) -> str:
    return str(v).replace("&", "&").replace("<", "<").replace(">", ">").replace('"', '"')

CROP_TEMPLATE = (
    '    crs:HasCrop="True"\n'
    '    crs:CropTop="{top:.6f}"\n'
    '    crs:CropLeft="{left:.6f}"\n'
    '    crs:CropBottom="{bottom:.6f}"\n'
    '    crs:CropRight="{right:.6f}"\n'
    '    crs:CropAngle="{angle:.4f}"\n'
    '    crs:CropConstrainToWarp="0"\n'
)


def orient_crop(crop: dict, orientation: Optional[int]) -> dict:
    """Map a normalized crop rect into Lightroom's oriented display space.

    EXIF orientation: 1=normal, 3=180, 6=90 CW, 8=90 CCW.
    """
    t, l = float(crop["top"]), float(crop["left"])
    b, r = float(crop["bottom"]), float(crop["right"])
    a = float(crop.get("angle", 0.0) or 0.0)
    o = orientation or 1
    if o == 3:      # 180
        return {"top": 1 - b, "left": 1 - r, "bottom": 1 - t, "right": 1 - l, "angle": a}
    if o == 6:      # 90 CW
        return {"top": l, "left": 1 - b, "bottom": r, "right": 1 - t, "angle": a}
    if o == 8:      # 90 CCW
        return {"top": 1 - r, "left": t, "bottom": 1 - l, "right": b, "angle": a}
    return {"top": t, "left": l, "bottom": b, "right": r, "angle": a}


def format_exposure(ev: float) -> str:
    """INVARIANT 2: signed, exactly two decimals."""
    return f"{ev:+.2f}"


def _fmt_generic(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v}"


def apply_residual_to_preset(preset: dict, deltas: Dict[str, float], 
                              confidence: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Apply predicted deltas (with confidence weighting) to preset values.
    
    Args:
        preset: Parsed preset dict
        deltas: Predicted delta corrections {internal_name: delta}
        confidence: Optional confidence per parameter {internal_name: conf}
        
    Returns:
        Final develop settings {internal_name: final_value}
    """
    return apply_preset_to_deltas(preset, deltas, confidence)


def build_final_develop(frame: Frame, preset: Optional[dict], 
                        ai_deltas: Optional[Dict[str, float]] = None,
                        ai_confidence: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Build final develop settings by combining preset with AI deltas.
    
    If preset is provided: final = preset + ai_delta * confidence
    If preset is None: final = ai_deltas (absolute predictions)
    
    Args:
        frame: Frame with metadata
        preset: Optional preset dict
        ai_deltas: AI predicted deltas {internal_name: delta}
        ai_confidence: AI confidence per parameter {internal_name: conf}
        
    Returns:
        Final develop settings {crs_key: value}
    """
    if preset is not None and ai_deltas is not None:
        # Preset-aware residual mode
        final_internal = apply_residual_to_preset(preset, ai_deltas, ai_confidence)
        
        # Convert internal names to crs keys
        final_crs = {}
        for int_name, value in final_internal.items():
            param = BY_NAME.get(int_name)
            if param:
                final_crs[param.crs] = value
        return final_crs
    elif ai_deltas is not None:
        # AI Profile mode (absolute predictions)
        final_crs = {}
        for int_name, value in ai_deltas.items():
            param = BY_NAME.get(int_name)
            if param:
                final_crs[param.crs] = value
        return final_crs
    else:
        # Frame's existing develop settings (internal names) -> convert to CRS keys
        final_crs = {}
        for int_name, value in (frame.develop or {}).items():
            param = BY_NAME.get(int_name)
            # Backward compat: also accept old "exposure" key
            if param is None and int_name == "exposure":
                param = BY_NAME.get("exposure_delta")
            if param:
                final_crs[param.crs] = value
        return final_crs


def build_xmp(frame: Frame, apply_groups=None, preset: Optional[dict] = None,
              straighten: bool = False, color_profile: Optional[str] = None,
              hide_history: bool = False, masking: bool = False,
              mask_intent: str = "subject_brighten",
              mask_intensity: str = "medium",
              ai_deltas: Optional[Dict[str, float]] = None,
              ai_confidence: Optional[Dict[str, float]] = None,
              labels: Optional[object] = None, ai_profile: Optional[bool] = None) -> str:
    """Render a sidecar.

    apply_groups: UI groups to apply ("wb","exposure","tone","presence","color",
      "crop"). None = apply everything (default; preserves invariants).
    preset: the FULL preset dict (attrs + elements). When present, the preset's
      entire develop recipe — basic, tone curve, HSL, color grading, calibration,
      split toning, look — is written verbatim, and the AI corrects WB/exposure
      on top via residual prediction.
    ai_deltas: AI predicted residual corrections {internal_name: delta}
    ai_confidence: AI confidence per parameter {internal_name: conf}
    """
    enabled = set(UI_GROUPS) if apply_groups is None else set(apply_groups)
    rating, label, _pick = SETTINGS.cull_mapping.for_bucket(frame.bucket or "Extra")

    lines = [f'    xmp:Rating="{rating}"', f'    xmp:Label="{label}"']
    element_lines: list[str] = []

    # Build final develop settings
    final_develop = build_final_develop(frame, preset, ai_deltas, ai_confidence)

    if ai_profile is False:
        final_develop = {k: v for k, v in final_develop.items()
                         if k in {"Temperature", "Tint", "Exposure2012"}}
        # Keep the selected preset's look while allowing the independent WB/exposure tools.
        for key, value in ((preset or {}).get("attrs") or {}).items():
            if key in BY_CRS and key not in {"Temperature", "Tint", "Exposure2012"}:
                try:
                    final_develop[key] = float(value)
                except (TypeError, ValueError):
                    pass

    if preset:
        # --- FULL preset passthrough (everything except what we control) ---
        # When we have AI corrections for tone/presence/color, don't write the
        # preset's values for those groups — the AI-corrected versions will be
        # written below. This avoids duplicate crs: attributes in the XMP.
        ai_groups = set()
        if "tone" in enabled: ai_groups.add("tone")
        if "presence" in enabled: ai_groups.add("presence")
        if "color" in enabled: ai_groups.add("color")
        # A slider switched on INDIVIDUALLY must also be withheld from the preset
        # passthrough, or the preset's value and the AI's would both be written and
        # Lightroom would see a duplicate crs: attribute.
        ai_names = {p.crs for p in PARAMS if slider_enabled(p, enabled)}
        for key, val in (preset.get("attrs") or {}).items():
            if key in _CONTROLLED or key in _PRESET_META:
                continue
            param = BY_CRS.get(key)
            if param and (param.group in ai_groups or key in ai_names):
                continue  # AI will write the corrected value
            lines.append(f'    crs:{key}="{_esc(val)}"')
        for el in (preset.get("elements") or []):
            tag = el.lstrip("<").split(">", 1)[0].split()[0]  # e.g. crs:ToneCurvePV2012
            name = tag[4:] if tag.startswith("crs:") else tag
            if name in _CONTROLLED or name in _PRESET_META:
                continue
            param = BY_CRS.get(name)
            if param and (param.group in ai_groups or name in ai_names):
                continue  # AI will write the corrected value
            element_lines.append("   " + el)
        if not color_profile:
            color_profile = preset.get("color_profile")
        has_look = any("crs:Look" in e for e in (preset.get("elements") or []))
    else:
        # --- AI Profile: write predicted sliders for the enabled groups ---
        has_look = False

    # --- White balance (AI residual, on top of preset). INVARIANT: Custom when we write temp/tint ---
    # Temperature and Tint can be toggled together ("wb") or one at a time. The
    # WhiteBalance="Custom" invariant applies as soon as EITHER is written — "As Shot"
    # would make Lightroom discard whichever one we did write.
    want_temp = slider_enabled(BY_NAME["temp_delta"], enabled)
    want_tint = slider_enabled(BY_NAME["tint_delta"], enabled)
    temp = final_develop.get("Temperature", frame.resolved_temp)
    tint = final_develop.get("Tint", frame.resolved_tint)
    if (want_temp and temp is not None) or (want_tint and tint is not None):
        lines.append('    crs:WhiteBalance="Custom"')
        if want_temp and temp is not None:
            lines.append(f'    crs:Temperature="{int(round(temp))}"')
        if want_tint and tint is not None:
            lines.append(f'    crs:Tint="{int(round(tint)):+d}"')

    # --- Exposure (AI residual, on top) ---
    if slider_enabled(BY_NAME["exposure_delta"], enabled):
        ev = final_develop.get("Exposure2012", 0.0)
        # Same order as catalog writes: once the final tone exists, re-evaluate face +
        # histogram, apply the small correction, then the final limits. Only for the
        # trained exposure written as an absolute value (not a preset residual).
        if (frame.resolved_exposure is not None and abs(float(ev) - float(frame.resolved_exposure)) < 1e-6
                and (frame.layer3 or {}).get("exp_learned_direct")):
            from .catalog_write import _refine_trained_exposure
            preset_attrs = (preset or {}).get("attrs") or {}
            tone = {}
            for key in ("Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Contrast2012"):
                value = final_develop.get(key, preset_attrs.get(key))
                try:
                    tone[key] = float(value or 0.0)
                except (TypeError, ValueError):
                    tone[key] = 0.0
            _refine_trained_exposure(frame, tone)
            ev = frame.resolved_exposure
        lines.append(f'    crs:Exposure2012="{format_exposure(ev)}"')  # INVARIANT 2

    # --- Tone (AI residual) --- each slider gated on its own, so "keep the AI's
    # shadows but leave my highlights alone" is expressible. A bare "tone" in `enabled`
    # still turns on all five, so existing callers are unchanged.
    for name in ["Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012"]:
        if name not in final_develop:
            continue
        param = BY_CRS.get(name)
        if param and slider_enabled(param, enabled):
            lines.append(f'    crs:{name}="{format_param(param, final_develop[name])}"')

    # --- Presence (AI residual) ---
    if "presence" in enabled:
        for name in ["Texture", "Clarity2012", "Dehaze", "Vibrance", "Saturation"]:
            if name in final_develop:
                param = BY_CRS.get(name)
                if param:
                    lines.append(f'    crs:{name}="{format_param(param, final_develop[name])}"')

    # --- Color (AI residual) ---
    if "color" in enabled:
        # These come from preset elements (tone curve, HSL, calibration, split toning)
        # or from AI if no preset
        pass  # Handled by preset passthrough or frame.develop

    # --- Camera profile (skip if the preset carries its own Look) ---
    if color_profile and not has_look:
        lines.append(f'    crs:CameraProfile="{_esc(color_profile)}"')

    # --- crop / straighten ---
    if ("crop" in enabled) and frame.layer3 and frame.layer3.get("crop"):
        oc = orient_crop(frame.layer3["crop"], frame.orientation)
        if straighten is False:
            oc["angle"] = float(frame.layer3["crop"].get("angle", 0.0) or 0.0)
        lines.append(CROP_TEMPLATE.format(**oc).rstrip("\n"))

    # --- AI Masking: subject-targeted local adjustment (radial gradient) ---
    if masking and frame.layer3 and frame.layer3.get("mask_region"):
        from ..masking import mask_correction_element
        element_lines.append("   " + mask_correction_element(
            frame.layer3["mask_region"], mask_intent, mask_intensity))

    # --- categorisation keywords (INVARIANT 7) ---
    # Additive metadata, emitted into the SAME element list the mask and crop use, so it
    # lands in the one permitted write. `labels` absent (categorisation off, or a frame it
    # could not place) simply adds nothing.
    if labels is not None:
        try:
            from ..culling.categorize.keywords import keyword_elements
            from ..culling.categorize.taxonomy import load as _load_taxonomy
            element_lines.extend(keyword_elements(labels, _load_taxonomy()))
        except Exception as e:                    # never fail a delivery over metadata
            import logging
            logging.getLogger("cullandedit.xmp").warning(
                "keyword emission skipped for %s (%s)", frame.basename, e)

    attrs = "\n".join(lines) + "\n"
    elements = ("\n".join(element_lines) + "\n") if element_lines else ""
    # Hide edit history: present a neutral toolkit signature so the sidecar
    # doesn't advertise the third-party editor (Lightroom reads XMP as one step).
    xmptk = "Adobe XMP Core 6.0.0" if hide_history else "CullAndEdit 0.1"
    return XMP_TEMPLATE.format(attrs=attrs, elements=elements, xmptk=xmptk)


def write_sidecar(frame: Frame, out_dir: Optional[Path] = None, apply_groups=None,
                  preset: Optional[dict] = None, straighten: bool = False,
                  color_profile: Optional[str] = None, hide_history: bool = False,
                  masking: bool = False, mask_intent: str = "subject_brighten",
                  mask_intensity: str = "medium",
                  ai_deltas: Optional[Dict[str, float]] = None,
                  ai_confidence: Optional[Dict[str, float]] = None,
                  labels: Optional[object] = None, ai_profile: Optional[bool] = None) -> Path:
    """Write one .xmp per RAW (same basename), then chmod 444. Returns its path."""
    # Same last gate as the catalog writer (delivery/validate_settings.py): unsafe values are
    # dropped so the slider keeps the preset's, and a wrong photo mapping writes nothing.
    from . import validate_settings
    if validate_settings.blocks_write(frame):
        raise ValueError(f"refusing to write a sidecar for {getattr(frame, 'basename', '?')}: "
                         + "; ".join(validate_settings.check_frame(frame)))
    validate_settings.sanitise(frame)
    raw = Path(frame.raw_path)
    target_dir = out_dir or raw.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    sidecar = target_dir / f"{raw.stem}.xmp"   # INVARIANT 4: same basename

    # Replace atomically so interruption never truncates an existing sidecar.
    import tempfile
    content = build_xmp(frame, apply_groups=apply_groups, preset=preset,
                  straighten=straighten, color_profile=color_profile,
                  hide_history=hide_history, masking=masking, mask_intent=mask_intent,
                  mask_intensity=mask_intensity,
                  ai_deltas=ai_deltas, ai_confidence=ai_confidence,
                  labels=labels, ai_profile=ai_profile)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target_dir,
                                         prefix=f".{raw.stem}.", suffix=".tmp", delete=False) as out:
            temporary = Path(out.name)
            out.write(content)
        os.chmod(temporary, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.replace(temporary, sidecar)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    frame.sidecar_path = str(sidecar)
    return sidecar

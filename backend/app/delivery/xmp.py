"""XMP sidecar writer — THE contract with Lightroom Classic.

INVARIANTS (violating any is a shipped bug; each is asserted by tests):
  1. crs:WhiteBalance="Custom" ALWAYS ("As Shot" silently discards Temp/Tint).
  2. Exposure formatted exactly as f"{ev:+.2f}" (signed, two decimals).
  3. Sidecars chmod 444 after writing.
  4. One sidecar per RAW, same basename, written BEFORE import.
  5. Crop written as Camera Raw crop tags, with EXIF orientation handled.
  6. (report.py) a per-job debug JSON of every frame's tier/deltas/Layer 3/bucket.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Optional

from ..config import SETTINGS
from ..ingest.job_model import Frame
from ..training.develop_params import BY_CRS, BY_NAME, UI_GROUPS, format_param, ui_group

XMP_TEMPLATE = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{xmptk}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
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
    return str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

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


def build_xmp(frame: Frame, apply_groups=None, preset: Optional[dict] = None,
              straighten: bool = False, color_profile: Optional[str] = None,
              hide_history: bool = False, masking: bool = False,
              mask_intent: str = "subject_brighten",
              mask_intensity: str = "medium") -> str:
    """Render a sidecar.

    apply_groups: UI groups to apply ("wb","exposure","tone","presence","color",
      "crop"). None = apply everything (default; preserves invariants).
    preset: the FULL preset dict (attrs + elements). When present, the preset's
      entire develop recipe — basic, tone curve, HSL, color grading, calibration,
      split toning, look — is written verbatim, and the AI corrects WB/exposure
      on top. When absent (AI Profile), the AI-predicted sliders are written.
    """
    enabled = set(UI_GROUPS) if apply_groups is None else set(apply_groups)
    rating, label, _pick = SETTINGS.cull_mapping.for_bucket(frame.bucket or "Extra")

    lines = [f'    xmp:Rating="{rating}"', f'    xmp:Label="{label}"']
    element_lines: list[str] = []

    if preset:
        # --- FULL preset passthrough (everything except what we control) ---
        for key, val in (preset.get("attrs") or {}).items():
            if key not in _CONTROLLED and key not in _PRESET_META:
                lines.append(f'    crs:{key}="{_esc(val)}"')
        for el in (preset.get("elements") or []):
            tag = el.lstrip("<").split(">", 1)[0].split()[0]  # e.g. crs:ToneCurvePV2012
            name = tag[4:] if tag.startswith("crs:") else tag
            if name not in _CONTROLLED and name not in _PRESET_META:
                element_lines.append("   " + el)
        if not color_profile:
            color_profile = preset.get("color_profile")
        has_look = any("crs:Look" in e for e in (preset.get("elements") or []))
    else:
        # --- AI Profile: write predicted sliders for the enabled groups ---
        has_look = False
        for name, v in (frame.develop or {}).items():
            p = BY_NAME.get(name)
            if p and v is not None and ui_group(p) in enabled:
                lines.append(f'    crs:{p.crs}="{format_param(p, v)}"')

    # --- White balance (AI, on top). INVARIANT: Custom when we write temp/tint ---
    if "wb" in enabled:
        temperature = int(round(frame.resolved_temp)) if frame.resolved_temp is not None else 5500
        tint = int(round(frame.resolved_tint)) if frame.resolved_tint is not None else 0
        lines.append('    crs:WhiteBalance="Custom"')
        lines.append(f'    crs:Temperature="{temperature}"')
        lines.append(f'    crs:Tint="{tint:+d}"')

    # --- Exposure (AI, on top) ---
    if "exposure" in enabled:
        ev = frame.resolved_exposure if frame.resolved_exposure is not None else 0.0
        lines.append(f'    crs:Exposure2012="{format_exposure(ev)}"')  # INVARIANT 2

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
                  mask_intensity: str = "medium") -> Path:
    """Write one .xmp per RAW (same basename), then chmod 444. Returns its path."""
    raw = Path(frame.raw_path)
    target_dir = out_dir or raw.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    sidecar = target_dir / f"{raw.stem}.xmp"   # INVARIANT 4: same basename

    if sidecar.exists():
        os.chmod(sidecar, stat.S_IWUSR | stat.S_IRUSR)
    sidecar.write_text(
        build_xmp(frame, apply_groups=apply_groups, preset=preset,
                  straighten=straighten, color_profile=color_profile,
                  hide_history=hide_history, masking=masking, mask_intent=mask_intent,
                  mask_intensity=mask_intensity),
        encoding="utf-8")

    os.chmod(sidecar, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # INVARIANT 3
    frame.sidecar_path = str(sidecar)
    return sidecar

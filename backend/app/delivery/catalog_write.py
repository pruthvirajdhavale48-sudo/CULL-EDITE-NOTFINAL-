"""Write develop settings DIRECTLY into a Lightroom .lrcat (SQLite).

Why this exists: Lightroom Classic treats its catalog database as the source of
truth and will NOT re-read XMP sidecars for photos already cataloged (only on a
fresh import or a manual Metadata > Read Metadata from File). To make edits show
the instant the photographer opens their catalog, we write the develop recipe
into `Adobe_imageDevelopSettings.text` (Lightroom's Lua-serialized settings).

SAFETY CONTRACT:
  * Lightroom MUST be closed — it holds a write lock; we detect a locked DB and
    refuse rather than risk corruption.
  * We back up the catalog ONCE to a rolling copy in the app data dir (never a
    new file beside the RAWs on every run) before the first write.
  * We only UPDATE columns that actually exist (schema varies by LrC version).
  * We match photos by base name + extension; unmatched frames are reported, not
    guessed.

The Lua text + digest are what Lightroom renders from on catalog open.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import time
import uuid
from pathlib import Path
from typing import Optional

from ..config import DATA_DIR
from ..ingest.job_model import Frame
from .xmp import _CONTROLLED, _PRESET_META

log = logging.getLogger("cullandedit.catalog_write")


# --- Lua serialization ------------------------------------------------------

def _clamp_slider(v: float) -> float:
    """Lightroom's tone sliders run -100..100; layering can overshoot that."""
    return max(-100.0, min(100.0, v))


def _layer_tone(base: float, correction: float) -> float:
    """Lay a per-photo tone correction on top of a preset's value.

    Not a plain sum. The correction was measured on the RAW photo ("32% of this frame is
    blown"), but the preset is about to recover much of that itself — it already pulls
    highlights to -66. Adding the full correction double-counts the same problem and
    pins the slider to -100, which is how a subtle preset turns into a crushed one.

    So a preset already pulling in the same direction has spent part of the correction:
    only the residual is applied. A preset pulling the OTHER way has spent none of it —
    the photo still needs the fix — so it lands in full.
    """
    if base == 0.0 or (base > 0) != (correction > 0):
        return _clamp_slider(base + correction)
    spent = min(1.0, abs(base) / 100.0)
    return _clamp_slider(base + correction * (1.0 - spent))


def _to_number(s):
    """'-5' -> -5, '+21' -> 21, '-0.01' -> -0.01, else None."""
    if s is None:
        return None
    try:
        t = str(s).strip().lstrip("+")
        if t == "":
            return None
        f = float(t)
        return int(f) if f.is_integer() and "." not in t and "e" not in t.lower() else f
    except ValueError:
        return None


_LUA_IDENT = re.compile(r"^[A-Za-z_]\w*$")


class _RawLua:
    """A pre-formatted Lua fragment emitted verbatim (e.g. a resolved profile
    Look copied byte-for-byte from the catalog, incl. RGBTable/FilterList)."""
    __slots__ = ("s",)

    def __init__(self, s: str):
        self.s = s


def _extract_braced(text: str, marker: str):
    """Return the brace-matched '{ … }' value that follows `marker` in `text`."""
    i = text.find(marker)
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        c = text[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[j:k + 1]
    return None


def _parse_lua_settings(text: str) -> dict:
    """Parse a develop 's = { … }' Lua blob into a dict of top-level entries so we
    can LAYER an edit on top of the photo's existing settings (keep old edits).
    Scalars/strings become Python values; nested { … } blocks (tone curves, Look/
    RGBTable, masks) are preserved verbatim as _RawLua."""
    if not text:
        return {}
    j = text.find("{")
    if j < 0:
        return {}
    brace = _extract_braced(text[j:], "")
    if not brace:
        return {}
    body = brace[1:-1]
    out: dict = {}
    i, n = 0, len(body)
    try:
        while i < n:
            while i < n and body[i] in " \t\r\n,":
                i += 1
            if i >= n:
                break
            m = re.match(r'([A-Za-z_]\w*|\["[^"]+"\])\s*=\s*', body[i:])
            if not m:
                break
            key = m.group(1)
            if key.startswith("["):
                key = key[2:-2]
            i += m.end()
            if i < n and body[i] == "{":
                depth, start = 0, i
                while i < n:
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    i += 1
                out[key] = _RawLua(body[start:i])
            elif i < n and body[i] == '"':
                j2, buf = i + 1, ""
                while j2 < n:
                    if body[j2] == "\\" and j2 + 1 < n:
                        buf += body[j2 + 1]; j2 += 2; continue
                    if body[j2] == '"':
                        j2 += 1; break
                    buf += body[j2]; j2 += 1
                out[key], i = buf, j2
            else:
                j2 = i
                while j2 < n and body[j2] not in ",}\n":
                    j2 += 1
                raw = body[i:j2].strip()
                num = _to_number(raw)
                out[key] = num if num is not None else (
                    True if raw == "true" else False if raw == "false" else raw)
                i = j2
    except Exception:  # noqa: BLE001 — never corrupt on a parse hiccup
        return {}
    return out


def _lua_scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v) if isinstance(v, float) else str(v)
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _lua(value, indent: int = 1) -> str:
    """Recursively serialize a Python value to Lightroom's Lua develop format.

    dict -> { key = ..., }  (keys sorted; non-identifier keys use ["k"])
    list -> { v1, v2, }      (arrays: tone curves, etc.)
    scalar -> number / "string" / bool
    _RawLua -> emitted verbatim
    """
    if isinstance(value, _RawLua):
        return value.s
    pad = "\t" * indent
    close = "\t" * (indent - 1)
    if isinstance(value, dict):
        lines = ["{"]
        for k in sorted(value, key=str):
            key = k if _LUA_IDENT.match(str(k)) else f'["{k}"]'
            lines.append(f"{pad}{key} = {_lua(value[k], indent + 1)},")
        lines.append(close + "}")
        return "\n".join(lines)
    if isinstance(value, (list, tuple)):
        lines = ["{"]
        for item in value:
            lines.append(f"{pad}{_lua(item, indent + 1)},")
        lines.append(close + "}")
        return "\n".join(lines)
    return _lua_scalar(value)


def _lua_doc(settings: dict) -> str:
    return "s = " + _lua(settings, 1)


# --- develop recipe (parallel to xmp.build_xmp, but Lua) ---------------------

_TONE_TAGS = ("ToneCurvePV2012", "ToneCurvePV2012Red",
              "ToneCurvePV2012Green", "ToneCurvePV2012Blue")

# Colour-grade keys. When a PRESET is applied in keep-edits mode we strip these
# from the photo's existing settings first, so the preset owns the colour grade
# exactly like a clean manual "apply preset" — otherwise the photographer's old
# colour (Aftershoot split-toning, colour grading, HSL/calibration saturation the
# preset doesn't redefine) survives underneath and the edit looks more saturated
# than the preset. Tone / exposure / crop / masks are kept.
_COLOR_KEY_EXACT = frozenset({
    "Saturation", "Vibrance", "ShadowTint", "CurveRefineSaturation",
    "RedHue", "RedSaturation", "GreenHue", "GreenSaturation", "BlueHue", "BlueSaturation",
    # The BASE profile the preset's creative Look sits on. These photos carry
    # "Camera Standard" (Canon's saturated picture style) from the Aftershoot edit;
    # leaving it under the Look double-saturates the result. The preset/Look sets
    # the correct neutral base itself.
    "CameraProfile", "CameraProfileDigest",
})
_COLOR_KEY_PREFIXES = ("HueAdjustment", "SaturationAdjustment", "LuminanceAdjustment",
                       "GrayMixer", "SplitToning", "ColorGrade", "PointColor")


def _strip_color_keys(s: dict) -> None:
    """Remove the colour-grade family from a parsed settings dict, in place, so a
    preset's colour becomes authoritative (see _COLOR_KEY_EXACT / _PREFIXES)."""
    for key in list(s):
        if key in _COLOR_KEY_EXACT or key.startswith(_COLOR_KEY_PREFIXES):
            del s[key]


# How hard to calm the preset's saturation via the Vibrance/Saturation sliders
# (0 = leave the preset's own slider values UNTOUCHED, 1 = fully flat). Default 0:
# the user wants the preset's sliders kept exactly — the profile Amount below is
# the single saturation lever.
PRESET_DESATURATE = float(os.environ.get("CULLEDIT_PRESET_DESATURATE", "0.0"))

# Creative-profile (Look) strength. Kept at FULL (1.0 = Amount 100), exactly as the
# preset defines — the profile was never the cause of the over-saturation; stacking
# it on the leftover "Camera Standard" base was. Left as a dial in case a profile
# ever needs easing.
PROFILE_AMOUNT = float(os.environ.get("CULLEDIT_PROFILE_AMOUNT", "1.0"))


def _scale_look_amount(look, amount: float):
    """Dial a creative profile (Look) back to `amount` (0..1), so its baked-in
    colour/saturation blends toward the neutral base. Handles the verbatim resolved
    Look (_RawLua) and the rebuilt dict form. Also flips SupportsAmount=true so
    Lightroom honours the reduced amount on an externally-written edit."""
    if amount is None or amount >= 1.0:
        return look
    a = round(max(0.0, min(1.0, amount)), 3)
    if isinstance(look, _RawLua):
        raw = re.sub(r"(\{\s*Amount = )1\b", rf"\g<1>{a}", look.s, count=1)
        raw = raw.replace("SupportsAmount = false", "SupportsAmount = true")
        return _RawLua(raw)
    if isinstance(look, dict):
        look = dict(look)
        look["Amount"] = a
        look["SupportsAmount"] = True
        return look
    return look


def _calm_saturation(s: dict, strength: float = PRESET_DESATURATE) -> None:
    """Pull back ONLY the saturation boosters a preset carries, in place, so vivid
    subjects (e.g. a red bridal lehenga) stop over-saturating — while keeping the
    preset's hues, tone and character. strength 0..1 (0 = no change).

    Targets the real saturation levers: CurveRefineSaturation and Vibrance (global
    boosters), positive HSL/calibration saturations, colour-grade & split-tone
    saturations, and a small global Saturation nudge. Negative (desaturating)
    values are left alone so we never *add* saturation anywhere.
    """
    if strength <= 0:
        return
    keep = 1.0 - strength

    def scale(k: str, factor: float) -> None:
        v = s.get(k)
        if isinstance(v, (int, float)):
            s[k] = int(round(v * factor))

    # Global boosters — the two biggest contributors.
    scale("CurveRefineSaturation", keep)         # e.g. 100 -> 50
    scale("Vibrance", keep * 0.7)                # vibrance skews vivid; cut harder
    # Small global saturation nudge down.
    cur = s.get("Saturation", 0)
    if isinstance(cur, (int, float)):
        s["Saturation"] = int(round(cur)) - int(round(15 * strength))
    # Positive HSL & calibration saturations (calm reds/oranges/skin), keep negatives.
    for k in list(s):
        v = s.get(k)
        if not isinstance(v, (int, float)) or v <= 0:
            continue
        if k.startswith("SaturationAdjustment") or k in (
                "RedSaturation", "GreenSaturation", "BlueSaturation"):
            s[k] = int(round(v * keep))
    # Colour-grade & split-tone saturations.
    for k in ("ColorGradeGlobalSat", "ColorGradeMidtoneSat", "ColorGradeShadowSat",
              "ColorGradeHighlightSat", "SplitToningShadowSaturation",
              "SplitToningHighlightSaturation"):
        scale(k, keep)


def _parse_curve(element: str):
    """Flatten <crs:...><rdf:Seq><rdf:li>0, 4</rdf:li>...  ->  [0,4,...]."""
    pts = re.findall(r"<rdf:li>\s*([\d.]+)\s*,\s*([\d.]+)\s*</rdf:li>", element)
    out = []
    for a, b in pts:
        out.extend([int(float(a)), int(float(b))])
    return out


def _parse_look(element: str, ref: Optional[dict] = None) -> Optional[dict]:
    """Look table in Lightroom's APPLIED (resolved) form so the profile binds and
    shows its Amount slider — matching how LrC itself writes it when you pick the
    profile by hand (verified against a real catalog):

        Look = { Amount = 1, Copyright = "...", Group = {...}, Name = "...",
                 Parameters = { ... }, SupportsAmount = false, UUID = "..." }

    NOT the preset's stubbed reference form (`Stubbed = true`, `Cluster`), which
    LrC treats as unresolved and won't fully apply. `ref` carries the version-
    specific Parameters copied from an existing resolved copy in the catalog.
    """
    name = re.search(r'crs:Name="([^"]*)"', element)
    if not name:
        return None
    # SupportsAmount=true makes Lightroom render the profile's Amount slider for an
    # externally-written edit (a manual apply stores false but LrC knows the
    # installed profile is amount-adjustable at runtime; an external write doesn't
    # get that resolution, so we state it explicitly).
    look: dict = {"Name": name.group(1), "Amount": 1, "SupportsAmount": True}
    copyright = re.search(r'crs:Copyright="([^"]*)"', element)
    if copyright:
        look["Copyright"] = copyright.group(1)
    uuid = re.search(r'crs:UUID="([^"]*)"', element)
    if uuid:
        look["UUID"] = uuid.group(1)
    if ref and ref.get("parameters"):
        look["Parameters"] = ref["parameters"]
    # The profile's Group (e.g. "G-Presets - Pack 06 - Profiles") as a Lua subtable.
    grp = re.search(r'<crs:Group>.*?xml:lang="x-default">([^<]*)<', element, re.S)
    if grp and grp.group(1).strip():
        look["Group"] = {"x-default": grp.group(1).strip()}
    return look


# All Local* fields a mask correction carries (unset ones default to 0).
_LOCAL_FIELDS = (
    "LocalBlacks2012", "LocalBrightness", "LocalClarity", "LocalClarity2012",
    "LocalContrast", "LocalContrast2012", "LocalDefringe", "LocalDehaze",
    "LocalExposure", "LocalExposure2012", "LocalGrain", "LocalHighlights2012",
    "LocalHue", "LocalLuminanceNoise", "LocalMoire", "LocalSaturation",
    "LocalShadows2012", "LocalSharpness", "LocalTemperature", "LocalTexture",
    "LocalTint", "LocalToningHue", "LocalToningSaturation", "LocalWhites2012",
)


def _mask_shape(mask_type: str, region: dict, invert: bool) -> dict:
    """One CorrectionMasks entry of the requested kind over `region`.
    invert=True targets OUTSIDE the region (background intents)."""
    l, t = round(float(region["left"]), 6), round(float(region["top"]), 6)
    r, b = round(float(region["right"]), 6), round(float(region["bottom"]), 6)
    base = {"MaskActive": True, "MaskBlendMode": 0, "MaskID": str(uuid.uuid4()).upper(),
            "MaskInverted": invert, "MaskSyncID": uuid.uuid4().hex.upper(), "MaskValue": 1}
    if mask_type == "brush":
        # Fill the subject box with overlapping brush dabs (r=radius, d=x y).
        rad = max(0.03, min(0.10, min(r - l, b - t) / 3))
        nx = max(2, int((r - l) / (rad * 0.8)))
        ny = max(2, int((b - t) / (rad * 0.8)))
        dabs = [f"r {rad:.6f}"]
        for iy in range(ny + 1):
            y = t + (b - t) * iy / ny
            for ix in range(nx + 1):
                dabs.append(f"d {l + (r - l) * ix / nx:.6f} {y:.6f}")
        base.update({"Dabs": dabs, "Flow": 1, "Radius": 0, "What": "Mask/Paint"})
    elif mask_type == "subject":
        # AI subject mask — Lightroom recomputes the actual cut-out on open /
        # "Update AI Settings" (hasAIMasks flag set on the row).
        base.update({"MaskName": "Subject 1", "MaskSubType": 1, "MaskVersion": 1,
                     "ReferencePoint": "0.500000 0.500000", "What": "Mask/Image"})
    else:  # radial
        base.update({"Angle": 0, "Top": t, "Left": l, "Bottom": b, "Right": r,
                     "Feather": 75, "Flipped": not invert, "MaskName": "Radial Gradient 1",
                     "Midpoint": 50, "Roundness": 0, "Version": 2,
                     "What": "Mask/CircularGradient"})
    return base


def _mask_correction_lua(region: dict, intent: str, intensity: str,
                         mask_type: str = "radial") -> dict:
    """A local correction (Lightroom MaskGroupBasedCorrections entry) over the
    subject region: mask_type = radial | brush | subject; intent picks the Local*
    amounts; intensity scales them; subject/background target sets inside/outside."""
    from ..masking import INTENTS, INTENSITY, DEFAULT_INTENT, DEFAULT_INTENSITY
    spec = INTENTS.get(intent, INTENTS[DEFAULT_INTENT])
    factor = INTENSITY.get(intensity, INTENSITY[DEFAULT_INTENSITY])
    invert = spec["target"] != "subject"      # background intents target outside
    locals_ = {k: 0 for k in _LOCAL_FIELDS}
    locals_["LocalCurveRefineSaturation"] = 100
    for k, base in spec["amounts"].items():
        lim = 4.0 if k == "LocalExposure2012" else 1.0
        locals_[k] = round(max(-lim, min(lim, base * factor)), 6)
    cx = round((float(region["left"]) + float(region["right"])) / 2, 6)
    cy = round((float(region["top"]) + float(region["bottom"])) / 2, 6)
    correction = {
        "CorrectionActive": True, "CorrectionAmount": 1,
        "CorrectionID": str(uuid.uuid4()).upper(),
        "CorrectionMasks": [_mask_shape(mask_type, region, invert)],
        "CorrectionName": spec["label"],
        "CorrectionReferenceX": cx, "CorrectionReferenceY": cy,
        "CorrectionSyncID": uuid.uuid4().hex.upper(), "What": "Correction",
    }
    correction.update(locals_)
    return correction


def develop_lua(frame: Frame, preset: Optional[dict], apply_groups,
                color_profile: Optional[str], profile_ref: Optional[dict] = None,
                mask_intent: str = "subject_brighten",
                mask_intensity: str = "medium", mask_type: str = "radial",
                ai_profile: Optional[bool] = None, base_text: Optional[str] = None,
                process_version: str = "15.4") -> str:
    """Build the Lua develop-settings text for one frame.

    profile_ref (optional): version-specific profile data (Parameters + digest)
    copied from a resolved copy of this profile already in the catalog, so our
    Look matches Lightroom's own byte-for-byte.

    base_text (optional): the photo's EXISTING develop-settings Lua. When given,
    we LAYER our edit on top of it (keep the photographer's old edits) instead of
    starting from a clean slate — the preset / AI / WB / exposure keys we set win,
    every other existing key (tone curves, HSL the user set, masks, etc.) survives.
    """
    # Start from the existing edit (keep old edits) or a clean slate.
    s: dict = _parse_lua_settings(base_text) if base_text else {}
    # With a PRESET, it owns the colour grade — drop any colour the photo already
    # carried (old Aftershoot split-toning / colour grading / saturation) so the
    # result matches a clean manual "apply preset", not preset-stacked-on-old-colour.
    if preset is not None:
        _strip_color_keys(s)
    # Match the catalog's current Process Version (e.g. "15.4" = Process Version 6)
    # so Lightroom never prompts "Update Process Version" / downgrades the render.
    s["ProcessVersion"] = process_version
    s["Version"] = process_version
    has_look = False

    if preset:
        for key, val in (preset.get("attrs") or {}).items():
            if key in _CONTROLLED or key in _PRESET_META:
                continue
            num = _to_number(val)
            s[key] = num if num is not None else val
        for el in (preset.get("elements") or []):
            tag = el.lstrip("<").split(">", 1)[0].split()[0]
            name = tag[4:] if tag.startswith("crs:") else tag
            if name in _TONE_TAGS:
                pts = _parse_curve(el)
                if pts:
                    s[name] = pts
            elif name == "Look":
                # Prefer Lightroom's own resolved Look (verbatim, with RGBTable) so
                # the profile fully binds and shows its Amount slider; else rebuild.
                if profile_ref and profile_ref.get("look_raw"):
                    s["Look"] = _scale_look_amount(
                        _RawLua(profile_ref["look_raw"]), PROFILE_AMOUNT)
                    has_look = True
                else:
                    look = _parse_look(el, profile_ref)
                    if look:
                        s["Look"] = _scale_look_amount(look, PROFILE_AMOUNT)
                        has_look = True
        if not color_profile:
            color_profile = preset.get("color_profile")

    enabled = None if apply_groups is None else set(apply_groups)

    # Per-photo tone corrections (auto_tone) layered onto preset.
    # These are CONTENT-AWARE corrections (not AI style) and should always apply
    # when a preset is selected, regardless of the AI Profile toggle.
    if preset is not None and frame.auto_tone:
        from ..training.develop_params import BY_NAME, slider_enabled, ui_group
        for p_name, correction in frame.auto_tone.items():
            p = BY_NAME.get(p_name)
            if not p or p.group != "tone":
                continue
            if not slider_enabled(p, enabled):
                continue
            # For highlights, shadows, whites, blacks: use the per-image analysis
            # from frame.develop (which already has auto_tone baked in by resolver)
            # Do NOT re-apply auto_tone corrections here - they're already baked into frame.develop
            if p_name in ("highlights", "shadows", "whites", "blacks"):
                # Use the per-image analysis value already baked into frame.develop
                val = float(frame.develop.get(p_name, 0.0))
            else:
                # Layer the per-photo correction onto the preset's value
                val = _layer_tone(float(s.get(p.crs) or 0.0), float(correction))
            s[p.crs] = int(round(val)) if p.fmt == "int_signed" else round(val, 2)

    # AI-learned look (contrast, highlights, shadows, whites, blacks, parametric
    # tone curve, presence, calibration/HSL). Applied when the AI Profile toggle is
    # on. Runs AFTER the preset block, so with a preset selected the AI adjustments
    # LAYER ON TOP (AI wins for shared sliders; the preset's Look/profile survives).
    # Default (ai_profile None): on only when there's no preset, matching old behavior.
    ai_on = ai_profile if ai_profile is not None else (preset is None)
    if ai_on and frame.develop:
        from ..training.develop_params import BY_NAME, slider_enabled, ui_group
        for _name, _v in frame.develop.items():
            p = BY_NAME.get(_name)
            if not p or _v is None:
                continue
            if p.name in ("temp_delta", "tint_delta", "exposure"):
                continue  # handled by the WB / Exposure toggles below
            if not slider_enabled(p, enabled):
                continue
            # When a PRESET is chosen it owns the entire creative LOOK — its profile,
            # HSL, camera calibration, saturation/vibrance and tone curve define the
            # grade. The AI model (trained on vivid finished edits) must ONLY refine
            # per-photo TONE on top (contrast, highlights, shadows, whites, blacks).
            # Letting it write colour re-grades the preset — e.g. its calibration/HSL
            # hue turns a deep-red lehenga orange and over-saturates skin. With NO
            # preset, the AI applies its full learned look (colour included).
            if preset is not None and p.group != "tone":
                continue

            val = float(_v)
            # Tone sliders already have auto_tone layered above; don't double-apply
            if preset is not None and p.group == "tone":
                continue

            s[p.crs] = int(round(val)) if p.fmt == "int_signed" else round(val, 2)

    # White balance (AI White Balance) — only when the "wb" group is enabled.
    if enabled is None or "wb" in enabled:
        # Only write white balance when we actually MEASURED one. A photo with no anchor
        # (editing from Lightroom's rendered previews, where there is no camera neutral to
        # read) used to fall through to a flat 5500 K / tint 0 — silently replacing the
        # true white balance of every photo in the shoot with a guess. Writing nothing
        # leaves the photographer's existing WB exactly as it is.
        if frame.resolved_temp is not None:
            s["WhiteBalance"] = "Custom"
            # Defensive clamp: never write an invalid Kelvin/tint (LrC range).
            s["Temperature"] = max(2000, min(50000, int(round(frame.resolved_temp))))
            s["Tint"] = (max(-150, min(150, int(round(frame.resolved_tint))))
                         if frame.resolved_tint is not None else 0)

    # Exposure (AI Exposure) — only when the "exposure" group is enabled.
    # When disabled, don't write Exposure2012 at all (preserve existing catalog value).
    if enabled is None or "exposure" in enabled:
        if frame.resolved_exposure is not None:
            s["Exposure2012"] = round(frame.resolved_exposure, 2)
        # else: don't write Exposure2012 key — leave existing value untouched

    # Crop / straighten (AI Cropping + AI Straightening). frame.layer3["crop"] is a
    # normalized rect + angle; orient it into Lightroom's display space via EXIF.
    if (enabled is None or "crop" in enabled) and frame.layer3 and frame.layer3.get("crop"):
        from .xmp import orient_crop
        oc = orient_crop(frame.layer3["crop"], frame.orientation)
        s["HasCrop"] = True
        s["CropTop"] = round(float(oc["top"]), 6)
        s["CropLeft"] = round(float(oc["left"]), 6)
        s["CropBottom"] = round(float(oc["bottom"]), 6)
        s["CropRight"] = round(float(oc["right"]), 6)
        s["CropAngle"] = round(float(oc["angle"]), 4)
        s["CropConstrainToWarp"] = 0

    # Calm the preset's saturation boosters so vivid subjects (red bridal wear)
    # don't over-saturate. Only when a preset is applied — a preset-less AI edit
    # keeps the learned look. Runs last so it acts on the final preset values.
    if preset is not None:
        _calm_saturation(s)

    # Local corrections. AI Masking (subject-targeted) and AI Highlight Recovery share
    # the one MaskGroupBasedCorrections list, so a photo can carry both — a brightened
    # subject AND a recovered window behind them.
    corrections: list = []
    if frame.layer3 and frame.layer3.get("mask_region"):
        corrections.append(
            _mask_correction_lua(frame.layer3["mask_region"], mask_intent,
                                 mask_intensity, mask_type))
    if frame.layer3 and frame.layer3.get("highlight_corrections"):
        # Already-built Lightroom corrections (app/highlights). Each one is a blown
        # region with the people subtracted, moving only Exposure/Highlights/Whites.
        corrections.extend(frame.layer3["highlight_corrections"])
    if corrections:
        s["MaskGroupBasedCorrections"] = corrections

    # Profile. A creative profile (Look) sits on top of a NEUTRAL base CameraProfile
    # ("Adobe Standard"), exactly as Lightroom does when you apply the preset by hand.
    # This MUST override, not setdefault: these photos carry CameraProfile =
    # "Camera Standard" (Canon's saturated picture-style emulation) from the previous
    # Aftershoot edit, and stacking a creative Look on that saturated base is what
    # made the edit come out far more saturated than a manual apply of the same preset.
    if has_look:
        s["CameraProfile"] = "Adobe Standard"
        if profile_ref and profile_ref.get("digest"):
            s["CameraProfileDigest"] = profile_ref["digest"]
        else:
            s.pop("CameraProfileDigest", None)   # stale digest = wrong base profile
    elif color_profile:
        s["CameraProfile"] = color_profile

    return _lua_doc(s)


# --- catalog DB write --------------------------------------------------------

def lightroom_has_catalog_open(lrcat: Path) -> bool:
    """True when Lightroom Classic currently has this catalog open.

    LrC creates `<Catalog>.lrcat.lock` on open and removes it on close (that is how it
    stops two instances opening one catalog). If it is present, writing our verdicts into
    the .lrcat is unsafe: LrC holds the catalog in memory, will not show our changes until
    it is reopened, and — worse — can write its stale in-memory copy back over ours when it
    saves or closes, silently reverting the whole cull. So the write must refuse, not
    proceed. The `-wal`/`-shm` sidecars are a weaker hint (they can linger after a crash),
    so the `.lock` file is the signal we trust.
    """
    try:
        return (lrcat.with_suffix(lrcat.suffix + ".lock")).exists()
    except OSError:
        return False


def _rolling_backup(lrcat: Path) -> Optional[Path]:
    """Copy the catalog to a single rolling backup in the app data dir.

    One file per catalog (overwritten each run), so nothing accumulates beside
    the photographer's RAWs. Returns the backup path (or None if copy failed).
    """
    try:
        bdir = DATA_DIR / "catalog_backups"
        bdir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(str(lrcat.resolve()).encode()).hexdigest()[:10]
        dest = bdir / f"{lrcat.stem}.{digest}.lrcat.bak"
        shutil.copy2(lrcat, dest)
        return dest
    except OSError as e:
        log.warning("catalog backup failed: %s", e)
        return None


def _has_cols(con, table: str) -> set:
    try:
        return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return set()


def _lr_uuid() -> str:
    """Lightroom-style id_global: 32 uppercase hex chars (GUID without dashes)."""
    return uuid.uuid4().hex.upper()


def _cocoa_now() -> float:
    """Seconds since 2001-01-01 UTC — Lightroom's dateCreated epoch."""
    return time.time() - 978307200.0


def _sample(con, table: str, col: str):
    try:
        r = con.execute(
            f"SELECT {col} FROM {table} WHERE {col} IS NOT NULL LIMIT 1").fetchone()
        return r[0] if r else None
    except sqlite3.Error:
        return None


def _lua_val(raw: str):
    """Convert a raw Lua scalar token from an existing catalog to a Python value."""
    raw = raw.strip()
    if raw in ("true", "false"):
        return raw == "true"
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return raw[1:-1]
    n = _to_number(raw)
    return n if n is not None else raw


def _profile_cache_path() -> Path:
    return DATA_DIR / "profile_ref_cache.json"


def _cache_get(uuid: str) -> Optional[dict]:
    try:
        return json.loads(_profile_cache_path().read_text()).get(uuid)
    except (OSError, ValueError):
        return None


def _cache_put(uuid: str, ref: dict) -> None:
    try:
        p = _profile_cache_path()
        data = {}
        if p.exists():
            try:
                data = json.loads(p.read_text())
            except ValueError:
                data = {}
        data[uuid] = ref
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))
    except OSError as e:
        log.warning("profile cache write failed: %s", e)


def _find_reference_profile(con, uuid: Optional[str]) -> Optional[dict]:
    """Version-specific profile data (Parameters + CameraProfileDigest) so our
    Look matches Lightroom's resolved format exactly. Prefer a RESOLVED copy still
    in the catalog; otherwise fall back to what we cached from one previously
    (survives catalog restores/overwrites that wipe the live copy)."""
    if not uuid:
        return None
    try:
        # Require a RESOLVED copy (has RGBTable) applied at 100% (Amount = 1).
        row = con.execute(
            "SELECT text FROM Adobe_imageDevelopSettings "
            "WHERE text LIKE ? AND text LIKE '%RGBTable%' AND text LIKE '%Amount = 1,%' "
            "LIMIT 1", (f"%{uuid}%",)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return _cache_get(uuid)     # no live copy — use remembered values
    t = row[0]
    ref: dict = {}
    dm = re.search(r'CameraProfileDigest = "([0-9A-Fa-f]+)"', t)
    if dm:
        ref["digest"] = dm.group(1)
    # Copy Lightroom's FULLY RESOLVED Look verbatim (RGBTable/FilterList/PointColors
    # included) — that resolution is what makes LrC show the profile's Amount
    # slider. Use one applied at 100% so our Amount matches.
    look = _extract_braced(t, "Look = ")
    if look and re.match(r"\{\s*Amount = 1\b", look):
        ref["look_raw"] = look
    if ref:
        _cache_put(uuid, ref)       # remember for future runs
    return ref or None


def _reset_lua(process_version: str = "15.4") -> str:
    """A default (reset) develop snapshot for the 'Reset Settings' history step."""
    return _lua_doc({
        "ProcessVersion": process_version, "Version": process_version, "WhiteBalance": "As Shot",
        "Exposure2012": 0, "Contrast2012": 0, "Highlights2012": 0, "Shadows2012": 0,
        "Whites2012": 0, "Blacks2012": 0, "Texture": 0, "Clarity2012": 0, "Dehaze": 0,
        "Vibrance": 0, "Saturation": 0, "CameraProfile": "Adobe Standard",
    })


def _write_history_step(con, hist_cols: set, image_id: int, text: str, digest: str,
                        step_name: str = "CullAndEdit", when: Optional[float] = None):
    """Insert a develop history step for `image_id`; return its id_local (or None).

    The develop snapshot goes in `text` (Lightroom parses the step's settings from
    it; leaving it blank makes LrC index a nil field and crash). `valueString` /
    `relValueString` are the History panel's *value column* — kept blank so ours
    reads exactly like a hand-applied preset (no raw "s = {" caption). `when` sets
    dateCreated so steps order correctly (Reset before our edit).
    """
    try:
        new_id = con.execute(
            "SELECT COALESCE(MAX(id_local),0)+1 FROM Adobe_libraryImageDevelopHistoryStep"
        ).fetchone()[0]
        uuid = _lr_uuid()
        candidate = {
            "id_local": new_id,
            "id_global": uuid,
            "image": image_id,
            "dateCreated": _cocoa_now() if when is None else when,
            "name": step_name,
            "hasDevelopAdjustments": 1,
            "hasMasks": 0,
            "relValueString": "",
            "valueString": "",
            "text": text,
            "digest": digest,
        }
        cols = [c for c in candidate if c in hist_cols or c == "id_local"]
        con.execute(
            f"INSERT INTO Adobe_libraryImageDevelopHistoryStep ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' * len(cols))})",
            [candidate[c] for c in cols])
        return new_id, uuid
    except sqlite3.Error as e:
        log.warning("history step write failed (non-fatal): %s", e)
        return None, None


def _write_before_settings(con, dev_id: int, before_text: str, only_if_absent: bool = False):
    """Write the Before/After 'Before' snapshot into Adobe_imageDevelopBeforeSettings
    (the table Lightroom actually uses) and return its id_local, or None. Reuses an
    existing row for this photo's develop settings when present.

    only_if_absent: in keep-edits mode the "Before" is the photographer's ORIGINAL
    state, captured on the first run — on later re-runs we must NOT overwrite it
    with the now-already-edited settings, so we leave any existing row untouched."""
    try:
        cols = _has_cols(con, "Adobe_imageDevelopBeforeSettings")
        if not cols or "beforeText" not in cols:
            return None
        digest = hashlib.md5(before_text.encode("utf-8")).hexdigest()
        candidate = {
            "beforeText": before_text,
            "beforeDigest": digest,
            "beforeHasDevelopAdjustments": -1.0,   # -1 = the un-edited baseline
            "beforePresetID": "default",
            "developSettings": dev_id,
            "hasBigData": 0,
        }
        existing = None
        if "developSettings" in cols:
            r = con.execute("SELECT id_local FROM Adobe_imageDevelopBeforeSettings "
                            "WHERE developSettings = ?", (dev_id,)).fetchone()
            existing = r[0] if r else None
        if existing is not None and only_if_absent:
            return existing        # keep the original baseline; don't clobber it
        if existing is not None:
            setc = [c for c in candidate if c in cols]
            con.execute(f"UPDATE Adobe_imageDevelopBeforeSettings SET "
                        f"{', '.join(f'{c} = ?' for c in setc)} WHERE id_local = ?",
                        [candidate[c] for c in setc] + [existing])
            return existing
        new_id = con.execute(
            "SELECT COALESCE(MAX(id_local),0)+1 FROM Adobe_imageDevelopBeforeSettings"
        ).fetchone()[0]
        candidate["id_local"] = new_id
        insc = [c for c in candidate if c in cols or c == "id_local"]
        con.execute(f"INSERT INTO Adobe_imageDevelopBeforeSettings ({', '.join(insc)}) "
                    f"VALUES ({', '.join('?' * len(insc))})",
                    [candidate[c] for c in insc])
        return new_id
    except sqlite3.Error as e:
        log.warning("before-settings write failed (non-fatal): %s", e)
        return None
        return None


def write_to_catalog(lrcat_path: str, frames, apply_groups=None,
                     preset: Optional[dict] = None,
                     color_profile: Optional[str] = None,
                     make_backup: bool = True, progress_cb=None,
                     step_name: Optional[str] = None,
                     clear_history: bool = False,
                     mask_intent: str = "subject_brighten",
                     mask_intensity: str = "medium",
                     mask_type: str = "radial",
                     ai_profile: Optional[bool] = None,
                     keep_edits: bool = True) -> dict:
    """Write develop settings for `frames` into the catalog. Returns a report.

    keep_edits (default True): LAYER the AI/preset edit on top of each photo's
    EXISTING develop settings, so the photographer's old edits are preserved and
    Before/After shows their original vs the new look. When False, each photo is
    reset first (the old clean-slate behavior).
    """
    lrcat = Path(lrcat_path)
    if not lrcat.is_file():
        return {"ok": False, "error": "catalog file not found", "updated": 0}

    # Same guard as the cull writer: never write under an open Lightroom, or the edit is
    # shown stale and can be reverted when LrC saves.
    if lightroom_has_catalog_open(lrcat):
        return {"ok": False, "updated": 0, "lightroom_open": True,
                "error": "Lightroom has this catalog open — close it and try again."}

    # Backup lives in the app data dir ONLY — never beside the photographer's
    # catalog/RAWs. A single rolling copy, overwritten each run.
    backup = _rolling_backup(lrcat) if make_backup else None

    # Open read-write; a Lightroom lock surfaces as 'database is locked'.
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?mode=rw", uri=True, timeout=2.0)
    except sqlite3.Error as e:
        return {"ok": False, "error": f"cannot open catalog: {e}", "updated": 0}

    updated, missing = 0, []
    try:
        con.execute("PRAGMA busy_timeout=2000")
        dev_cols = _has_cols(con, "Adobe_imageDevelopSettings")
        if not dev_cols:
            return {"ok": False, "error": "not a Lightroom catalog (schema missing)", "updated": 0}
        set_cols = [c for c in ("text", "digest", "hasDevelopAdjustments",
                                "hasDevelopAdjustmentsEx", "processVersion",
                                "whiteBalance") if c in dev_cols]

        # Bookkeeping Lightroom uses to TRUST an edit (otherwise it resets on open):
        #   validatedForVersion — copy the catalog's own value so LrC won't re-validate;
        #   history step        — a real Adobe_libraryImageDevelopHistoryStep the develop
        #                         settings point at, so the edit is a committed step.
        validated = _sample(con, "Adobe_imageDevelopSettings", "validatedForVersion") \
            if "validatedForVersion" in dev_cols else None
        # Match this catalog's current Process Version (e.g. "15.4" = Process Version
        # 6) so Lightroom doesn't flag our edit as an older process and prompt to update.
        cat_pv = (_sample(con, "Adobe_imageDevelopSettings", "processVersion")
                  if "processVersion" in dev_cols else None) or "15.4"
        hist_cols = _has_cols(con, "Adobe_libraryImageDevelopHistoryStep")
        use_history = bool(hist_cols and "historySettingsID" in dev_cols)
        step_name = step_name or "CullAndEdit"

        # If the preset uses a creative profile (Look), find a resolved copy of it
        # already in this catalog so our write matches Lightroom's exact format.
        profile_ref = None
        look_uuid = None
        for el in ((preset or {}).get("elements") or []):
            if el.lstrip("<").startswith("crs:Look"):
                m = re.search(r'crs:UUID="([^"]*)"', el)
                look_uuid = m.group(1) if m else None
                break
        if look_uuid:
            profile_ref = _find_reference_profile(con, look_uuid)

        has_folder = bool(_has_cols(con, "AgLibraryFolder") and _has_cols(con, "AgLibraryRootFolder"))
        total = len(frames)
        seen = 0
        for f in frames:
            seen += 1
            if progress_cb:
                progress_cb("deliver", seen, total, f"Writing to catalog… ({seen}/{total})")
            base = Path(f.raw_path).stem
            ext = Path(f.raw_path).suffix.lstrip(".")
            parent = str(Path(f.raw_path).parent).rstrip("/") + "/"
            # Candidates by name+ext; disambiguate duplicates by folder path so a
            # basename reused across shoots writes to the RIGHT photo.
            if has_folder:
                cands = con.execute(
                    """
                    SELECT ai.id_local, ids.id_local,
                           COALESCE(rf.absolutePath,'') || COALESCE(fol.pathFromRoot,'') AS fpath
                    FROM AgLibraryFile lf
                    JOIN Adobe_images ai ON ai.rootFile = lf.id_local
                    LEFT JOIN Adobe_imageDevelopSettings ids ON ids.image = ai.id_local
                    LEFT JOIN AgLibraryFolder fol ON fol.id_local = lf.folder
                    LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fol.rootFolder
                    WHERE lower(lf.baseName) = lower(?) AND lower(lf.extension) = lower(?)
                    """, (base, ext)).fetchall()
            else:
                cands = con.execute(
                    """
                    SELECT ai.id_local, ids.id_local, ''
                    FROM AgLibraryFile lf
                    JOIN Adobe_images ai ON ai.rootFile = lf.id_local
                    LEFT JOIN Adobe_imageDevelopSettings ids ON ids.image = ai.id_local
                    WHERE lower(lf.baseName) = lower(?) AND lower(lf.extension) = lower(?)
                    """, (base, ext)).fetchall()
            if not cands:
                missing.append(f.raw_path)
                continue
            row = next((c for c in cands if c[2] and c[2].rstrip("/") + "/" == parent), cands[0])
            image_id, dev_id = row[0], row[1]

            # Keep-old-edits: read the photo's current develop text and layer on top.
            existing_text = None
            if keep_edits and dev_id is not None and "text" in dev_cols:
                r = con.execute("SELECT text FROM Adobe_imageDevelopSettings "
                                "WHERE id_local = ?", (dev_id,)).fetchone()
                existing_text = r[0] if r and r[0] else None

            text = develop_lua(f, preset, apply_groups, color_profile, profile_ref,
                               mask_intent, mask_intensity, mask_type, ai_profile,
                               base_text=existing_text if keep_edits else None,
                               process_version=cat_pv)
            # AI subject masks: flag the row so Lightroom recomputes the cut-out.
            has_ai = 1 if (mask_type == "subject" and f.layer3 and
                           f.layer3.get("mask_region")) else None
            digest = hashlib.md5(text.encode("utf-8")).hexdigest().upper()

            # A committed develop history step so Lightroom treats this as a real
            # edit (not an untrusted external change it resets on open). We only
            # drop our OWN prior step (same name) so re-runs don't stack duplicates
            # — never a blanket delete, which orphans references LrC then crashes on.
            # The Before/After "before" state is beforeSettingsIDCache -> a history
            # step. NEVER delete that step or null the reference, or "Before" goes
            # blank. Preserve it in both modes.
            before_id = None
            if dev_id is not None and "beforeSettingsIDCache" in dev_cols:
                r = con.execute("SELECT beforeSettingsIDCache FROM Adobe_imageDevelopSettings "
                                "WHERE id_local = ?", (dev_id,)).fetchone()
                before_id = r[0] if r and r[0] is not None else None

            hist_id, hist_uuid = None, None
            if use_history and image_id is not None:
                if clear_history:
                    # Hide Edit History: wipe cruft (leftover Reset Settings /
                    # duplicates / manual tweaks) but KEEP the Before baseline so
                    # Before/After still works. Result: [before baseline] + our step.
                    if before_id is not None:
                        con.execute("DELETE FROM Adobe_libraryImageDevelopHistoryStep "
                                    "WHERE image = ? AND id_local <> ?", (image_id, before_id))
                    else:
                        con.execute("DELETE FROM Adobe_libraryImageDevelopHistoryStep "
                                    "WHERE image = ?", (image_id,))
                elif keep_edits:
                    # APPEND ONLY — never delete a history step in keep-edits mode.
                    #
                    # The photographer's history is theirs. Edit, then dislike it and Reset
                    # every photo, then edit again — the earlier edit, the manual Reset
                    # Settings, and the new edit must ALL stay in the History panel. Our new
                    # step is written below with the current timestamp, so it becomes the
                    # CURRENT state and everything else sits under it as history, exactly the
                    # way Lightroom's own edits accumulate.
                    #
                    # We USED to delete our prior step + any 'Reset Settings' here to stop
                    # re-runs stacking — but that wiped the user's Reset and previous edit on
                    # every new run, which is the bug being fixed. Stacking a few steps is
                    # the correct, non-destructive behaviour.
                    pass
                elif before_id is not None:
                    # Clean-slate mode with a history baseline to protect.
                    con.execute("DELETE FROM Adobe_libraryImageDevelopHistoryStep "
                                "WHERE image = ? AND name IN (?, 'CullAndEdit', 'Reset Settings') "
                                "AND id_local <> ?", (image_id, step_name, before_id))
                else:
                    con.execute("DELETE FROM Adobe_libraryImageDevelopHistoryStep "
                                "WHERE image = ? AND name IN (?, 'CullAndEdit', 'Reset Settings')",
                                (image_id, step_name))
                now = _cocoa_now()
                if not keep_edits:
                    # Clean-slate mode: reset the previous edit, THEN apply ours —
                    # history reads "… → Reset Settings → Preset: X".
                    reset_text = _reset_lua(cat_pv)
                    _write_history_step(con, hist_cols, image_id, reset_text,
                                        hashlib.md5(reset_text.encode()).hexdigest().upper(),
                                        "Reset Settings", when=now - 2.0)
                # Keep-edits mode: no reset step — our edit lands as the current step
                # right on top of the photographer's existing history, named as the preset.
                hist_id, hist_uuid = _write_history_step(con, hist_cols, image_id, text,
                                              digest, step_name, when=now)

            # The develop-settings row id (existing, or the next new one) — the
            # Before row references it, and beforeSettingsIDCache references the Before row.
            target_dev_id = dev_id
            if target_dev_id is None:
                target_dev_id = con.execute(
                    "SELECT COALESCE(MAX(id_local),0)+1 FROM Adobe_imageDevelopSettings"
                ).fetchone()[0]
            # Before/After: the "Before" snapshot goes into Adobe_imageDevelopBeforeSettings
            # (the table Lightroom actually reads for "Before"). In keep-edits mode the
            # Before is the photographer's ORIGINAL state (their existing edit, or reset
            # if the photo was untouched), captured ONCE and never clobbered on re-runs.
            if keep_edits:
                before_text = existing_text or _reset_lua(cat_pv)
                before_row_id = _write_before_settings(con, target_dev_id, before_text,
                                                        only_if_absent=True)
            else:
                before_row_id = _write_before_settings(con, target_dev_id, _reset_lua(cat_pv))

            # hasDevelopAdjustmentsEx = 1.0 is the flag LrC uses for the grid
            # "edited" badge and Before/After (default -1.0 = treated as unedited).
            vals = {"text": text, "digest": digest, "hasDevelopAdjustments": 1,
                    "hasDevelopAdjustmentsEx": 1.0,
                    "processVersion": cat_pv, "whiteBalance": "Custom",
                    "historySettingsID": hist_uuid, "validatedForVersion": validated,
                    "hasAIMasks": has_ai}
            row_cols = [c for c in set_cols]
            if before_row_id is not None and "beforeSettingsIDCache" in dev_cols:
                vals["beforeSettingsIDCache"] = before_row_id
                row_cols.append("beforeSettingsIDCache")
            if hist_uuid is not None and "historySettingsID" in dev_cols:
                row_cols.append("historySettingsID")
            if validated is not None and "validatedForVersion" in dev_cols:
                row_cols.append("validatedForVersion")
            if has_ai is not None and "hasAIMasks" in dev_cols:
                row_cols.append("hasAIMasks")

            if dev_id is not None:
                assigns = ", ".join(f"{c} = ?" for c in row_cols)
                con.execute(f"UPDATE Adobe_imageDevelopSettings SET {assigns} WHERE id_local = ?",
                            [vals[c] for c in row_cols] + [dev_id])
            else:
                cols = ["id_local", "image"] + row_cols
                extra = [target_dev_id, image_id] + [vals[c] for c in row_cols]
                if "id_global" in dev_cols:
                    cols.append("id_global"); extra.append(_lr_uuid())
                con.execute(
                    f"INSERT INTO Adobe_imageDevelopSettings ({', '.join(cols)}) "
                    f"VALUES ({', '.join('?' * len(cols))})", extra)
            updated += 1

        con.commit()
        # CRITICAL: Lightroom catalogs run in SQLite WAL mode. Our commit lands in
        # the -wal sidecar; without a checkpoint, Lightroom can open the catalog
        # and never see our rows. Force the WAL to fold into the main .lrcat so the
        # write is durable and visible on next catalog open, then drop back to a
        # rollback journal so no -wal/-shm files linger beside the catalog (LrC
        # re-enables WAL itself on next open). Leaves the directory clean.
        try:
            mode = con.execute("PRAGMA journal_mode").fetchone()
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            con.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.Error as e:
            log.warning("wal checkpoint/cleanup failed: %s", e)
            mode = None
    except sqlite3.OperationalError as e:
        con.rollback()
        locked = "locked" in str(e).lower()
        return {"ok": False, "updated": updated, "backup": str(backup) if backup else None,
                "error": ("Lightroom is open — close it and try again."
                          if locked else f"catalog write failed: {e}")}
    except sqlite3.Error as e:
        con.rollback()
        return {"ok": False, "updated": updated, "error": f"catalog write failed: {e}"}
    finally:
        con.close()

    return {"ok": True, "updated": updated, "missing": len(missing),
            "backup": str(backup) if backup else None,
            "journal_mode": (mode[0] if mode else None)}


# --- Cull results -> Lightroom -------------------------------------------------
#
# Culling verdicts only ever lived inside CullAndEdit; the photographer then had to
# redo the whole cull by hand in Lightroom. This writes them where Lightroom looks.
#
# All three markers are set, because photographers filter on different ones and the
# three agree rather than compete:
#   Selected -> flag Pick,   5 stars, Green
#   Extra    -> unflagged,   4 stars, Yellow
#   Rejected -> flag Reject, 1 star,  Red
#
# The COLOURS are the photographer's to choose (Color Labels on the job-creation screen)
# and arrive as job.color_labels; these are only the fallback. They must match that
# panel's own defaults, or the app promises one colour and writes another.
#
# NOTE this OVERWRITES any existing rating/flag/label on the photos it touches — that
# is the point (it is a cull), and the rolling backup is the undo.
CULL_MARKS = {
    "Selected": {"pick": 1.0, "rating": 5.0, "label": "Green"},
    "Extra":    {"pick": 0.0, "rating": 4.0, "label": "Yellow"},
    "Rejected": {"pick": -1.0, "rating": 1.0, "label": "Red"},
}


def resolve_marks(color_labels: Optional[dict]) -> dict:
    """CULL_MARKS with the photographer's chosen colours swapped in.

    `color_labels` is {"Selected": "Green", "Extra": "Yellow", ...} from the job screen.
    "None" means write no colour label at all for that bucket, which Lightroom stores as
    an empty string — the flag and star rating still go in.
    """
    if not color_labels:
        return CULL_MARKS
    out = {}
    for bucket, m in CULL_MARKS.items():
        chosen = color_labels.get(bucket)
        label = m["label"] if chosen is None else ("" if chosen == "None" else chosen)
        out[bucket] = {**m, "label": label}
    return out


def _cull_sidecar_xml(rating: int, label: str) -> str:
    """A MINIMAL XMP sidecar carrying ONLY a star rating and colour label — no crs: develop
    block at all, so Lightroom reads the verdict on import without touching how the RAW
    renders (build_xmp always writes crs:HasSettings, which would mark the photo edited)."""
    attrs = [f'xmp:Rating="{int(rating)}"']
    if label:
        attrs.append(f'xmp:Label="{label}"')
    attr_block = "\n    ".join(attrs)
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="CullAndEdit">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        f'    {attr_block}/>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n'
    )


def write_cull_sidecars(frames, color_labels: Optional[dict] = None,
                        progress_cb=None) -> dict:
    """FOLDER cull (no catalog): write a minimal `.xmp` next to each RAW carrying its bucket's
    star rating + colour label (same scheme as the catalog write). Lightroom reads these on
    import, so the cull shows up as green/yellow/red labels and 5/3/1 stars.

    Pick/reject FLAGS cannot travel in a sidecar — Lightroom keeps flags in the catalog only —
    so the verdict rides on the label + rating, which DO import. The RAW files are never
    modified; each sidecar is a separate file (delete them to undo).
    """
    marks = resolve_marks(color_labels)
    todo = [f for f in frames
            if getattr(f, "bucket", None) in marks and getattr(f, "raw_path", None)]
    written = errors = 0
    for i, f in enumerate(todo):
        m = marks[f.bucket]
        raw = Path(f.raw_path)
        try:
            sidecar = raw.parent / f"{raw.stem}.xmp"        # same basename, beside the RAW
            if sidecar.exists():
                os.chmod(sidecar, stat.S_IWUSR | stat.S_IRUSR)
            sidecar.write_text(_cull_sidecar_xml(m["rating"], m.get("label") or ""),
                               encoding="utf-8")
            os.chmod(sidecar, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            f.sidecar_path = str(sidecar)
            written += 1
        except Exception as e:                              # noqa: BLE001 — per-file, keep going
            errors += 1
            log.debug("cull sidecar failed for %s: %s", getattr(f, "basename", "?"), e)
        if progress_cb and (i % 100 == 0 or i == len(todo) - 1):
            progress_cb("cull", i + 1, len(todo), "Writing cull tags (XMP)")
    return {"ok": written > 0 or not todo, "mode": "sidecar",
            "written": written, "errors": errors, "total": len(todo)}


def write_cull_to_catalog(lrcat_path: str, frames, make_backup: bool = True,
                          progress_cb=None, marks: Optional[dict] = None,
                          color_labels: Optional[dict] = None) -> dict:
    """Write each frame's cull bucket into the catalog as flag + rating + colour label.

    Frames with no `bucket` are skipped (never blanked) — an un-culled photo should
    keep whatever the photographer already put on it.
    """
    marks = marks or resolve_marks(color_labels)
    lrcat = Path(lrcat_path)
    if not lrcat.is_file():
        return {"ok": False, "error": "catalog file not found", "updated": 0}

    todo = [f for f in frames if getattr(f, "bucket", None) in marks]
    if not todo:
        return {"ok": True, "updated": 0, "missing": 0, "backup": None}

    # Refuse if Lightroom has the catalog open — writing under it would be shown stale and
    # could be reverted when LrC saves. Report it so the UI can say "close Lightroom and
    # re-cull" instead of the cull silently not reaching the catalog.
    if lightroom_has_catalog_open(lrcat):
        return {"ok": False, "updated": 0, "lightroom_open": True,
                "error": "Lightroom has this catalog open — close it and re-cull so the "
                         "results can be saved without being overwritten."}

    backup = _rolling_backup(lrcat) if make_backup else None
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?mode=rw", uri=True, timeout=2.0)
    except sqlite3.Error as e:
        return {"ok": False, "error": f"cannot open catalog: {e}", "updated": 0}

    updated, missing = 0, []
    counts = {b: 0 for b in marks}
    try:
        con.execute("PRAGMA busy_timeout=2000")
        img_cols = _has_cols(con, "Adobe_images")
        if not img_cols:
            return {"ok": False, "error": "not a Lightroom catalog (schema missing)", "updated": 0}

        # Only set columns this schema actually has, so an older/newer catalog degrades
        # to whichever markers it supports instead of failing the whole write.
        fields = [c for c in ("pick", "rating", "colorLabels") if c in img_cols]
        if not fields:
            return {"ok": False, "error": "catalog has no pick/rating/label columns", "updated": 0}
        touch = [c for c in ("touchTime", "touchCount") if c in img_cols]

        has_folder = bool(_has_cols(con, "AgLibraryFolder") and _has_cols(con, "AgLibraryRootFolder"))
        total = len(todo)
        for seen, f in enumerate(todo, start=1):
            if progress_cb:
                progress_cb("cull", seen, total, f"Writing cull to catalog… ({seen}/{total})")
            base = Path(f.raw_path).stem
            ext = Path(f.raw_path).suffix.lstrip(".")
            parent = str(Path(f.raw_path).parent).rstrip("/") + "/"
            # Same disambiguation as the develop write: name+ext, then folder path, so a
            # basename reused across shoots marks the RIGHT photo.
            if has_folder:
                cands = con.execute(
                    """
                    SELECT ai.id_local,
                           COALESCE(rf.absolutePath,'') || COALESCE(fol.pathFromRoot,'') AS fpath
                    FROM AgLibraryFile lf
                    JOIN Adobe_images ai ON ai.rootFile = lf.id_local
                    LEFT JOIN AgLibraryFolder fol ON fol.id_local = lf.folder
                    LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fol.rootFolder
                    WHERE lower(lf.baseName) = lower(?) AND lower(lf.extension) = lower(?)
                    """, (base, ext)).fetchall()
            else:
                cands = con.execute(
                    """
                    SELECT ai.id_local, ''
                    FROM AgLibraryFile lf
                    JOIN Adobe_images ai ON ai.rootFile = lf.id_local
                    WHERE lower(lf.baseName) = lower(?) AND lower(lf.extension) = lower(?)
                    """, (base, ext)).fetchall()
            if not cands:
                missing.append(f.raw_path)
                continue
            row = next((c for c in cands if c[1] and c[1].rstrip("/") + "/" == parent), cands[0])
            image_id = row[0]

            m = marks[f.bucket]
            vals = {"pick": m["pick"], "rating": m["rating"], "colorLabels": m["label"]}
            sets = [f"{c} = ?" for c in fields]
            params = [vals[c] for c in fields]
            # touchTime/touchCount are how Lightroom notices a row changed underneath it.
            if "touchTime" in touch:
                sets.append("touchTime = ?"); params.append(_cocoa_now())
            if "touchCount" in touch:
                sets.append("touchCount = COALESCE(touchCount,0) + 1")
            params.append(image_id)
            con.execute(f"UPDATE Adobe_images SET {', '.join(sets)} WHERE id_local = ?", params)
            updated += 1
            counts[f.bucket] += 1

        con.commit()
        try:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            con.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.Error as e:
            log.warning("wal checkpoint/cleanup failed: %s", e)
    except sqlite3.OperationalError as e:
        con.rollback()
        locked = "locked" in str(e).lower()
        return {"ok": False, "updated": updated, "backup": str(backup) if backup else None,
                "error": ("Lightroom is open — close it and try again."
                          if locked else f"catalog write failed: {e}")}
    except sqlite3.Error as e:
        con.rollback()
        return {"ok": False, "updated": updated, "error": f"catalog write failed: {e}"}
    finally:
        con.close()

    return {"ok": True, "updated": updated, "missing": len(missing),
            "counts": counts, "backup": str(backup) if backup else None}

"""Preset persistence + .xmp parsing."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ..config import DATA_DIR

PRESETS_DIR = DATA_DIR / "presets"
PRESETS_DIR.mkdir(parents=True, exist_ok=True)
INDEX = PRESETS_DIR / "index.json"

# crs: attributes that are structural, not creative adjustments.
_NON_ADJUSTMENT = {
    "crs:Version", "crs:ProcessVersion", "crs:HasSettings", "crs:AlreadyApplied",
    "crs:RawFileName", "crs:WhiteBalance",
}
_ATTR_RE = re.compile(r'\bcrs:([A-Za-z0-9_]+)\s*=\s*"')
_VAL_RE = re.compile(r'\bcrs:([A-Za-z0-9_]+)\s*=\s*"(-?\d+(?:\.\d+)?)"')
_NAME_RE = re.compile(r'crs:Name>\s*<rdf:Alt>\s*<rdf:li[^>]*>([^<]+)<', re.S)
_UUID_RE = re.compile(r'crs:UUID="([^"]+)"')
# Camera/color profile the preset was built on. Lightroom stores this several
# ways across versions/exports, so we try attribute, element, and Look forms.
_CAMERA_PROFILE_RE = re.compile(r'crs:CameraProfile\s*=\s*"([^"]+)"')
_CAMERA_PROFILE_EL_RE = re.compile(r'<crs:CameraProfile>\s*([^<]+?)\s*</crs:CameraProfile>')
# Creative "Look" (profile) name — element (rdf:Alt) and attribute forms.
_LOOK_NAME_RE = re.compile(r'<crs:Look>.*?<crs:Name>\s*<rdf:Alt>\s*<rdf:li[^>]*>([^<]+)<', re.S)
_LOOK_NAME_ATTR_RE = re.compile(r'<crs:Look\b[^>]*?\bcrs:Name\s*=\s*"([^"]+)"', re.S)
_LOOK_DESC_NAME_RE = re.compile(r'<crs:Look>.*?<rdf:Description[^>]*?\bcrs:Name\s*=\s*"([^"]+)"', re.S)


@dataclass
class Preset:
    id: str
    name: str
    adjustments: int
    source: str          # "xmp"
    origin_path: str
    kind: str = "user"   # user | free | store
    note: str = "Imported from .xmp file"
    active: bool = False
    values: dict = None  # parsed crs values {crs_key: float}
    color_profile: str = None  # detected camera/color profile (crs:CameraProfile / Look)
    attrs: dict = None       # ALL crs attributes {key: value_string}
    elements: list = None    # raw crs child-element XML (tone curve, look, color grading…)

    def to_dict(self) -> dict:
        return asdict(self)


def _count_adjustments(text: str) -> int:
    attrs = set(f"crs:{m}" for m in _ATTR_RE.findall(text))
    return len(attrs - _NON_ADJUSTMENT)


def _preset_name(text: str, fallback: str) -> str:
    m = _NAME_RE.search(text)
    if m:
        return m.group(1).strip()
    return fallback


def _parse_values(text: str) -> dict:
    out = {}
    for key, val in _VAL_RE.findall(text):
        if key not in _NON_ADJUSTMENT and f"crs:{key}" not in _NON_ADJUSTMENT:
            try:
                out[key] = float(val)
            except ValueError:
                pass
    return out


def _detect_color_profile(text: str) -> Optional[str]:
    for rx in (_CAMERA_PROFILE_RE, _CAMERA_PROFILE_EL_RE,
               _LOOK_NAME_RE, _LOOK_NAME_ATTR_RE, _LOOK_DESC_NAME_RE):
        m = rx.search(text)
        if m:
            val = m.group(1).strip()
            # ignore digests/UUIDs and empty values
            if val and not re.fullmatch(r'[0-9A-Fa-f]{16,}', val):
                return val
    return None


def _parse_full_settings(text: str):
    """Return (attrs, elements): ALL crs attributes + raw crs child elements.

    This captures the WHOLE develop recipe — basic sliders, HSL, color grading,
    calibration, split toning (attributes) AND the tone curve / Look / point
    curves (child elements) — so a preset applies completely, not partially.
    """
    from xml.dom import minidom
    try:
        dom = minidom.parseString(text)
    except Exception:
        # Fallback: attribute-only regex if the XML won't parse.
        attrs = {k: v for k, v in re.findall(r'\bcrs:([A-Za-z0-9_]+)\s*=\s*"([^"]*)"', text)}
        return attrs, []
    attrs, elements = {}, []
    for d in dom.getElementsByTagName("rdf:Description"):
        for i in range(d.attributes.length):
            a = d.attributes.item(i)
            if a.name.startswith("crs:"):
                attrs[a.name[4:]] = a.value
        for ch in d.childNodes:
            if ch.nodeType == ch.ELEMENT_NODE and ch.tagName.startswith("crs:"):
                elements.append(ch.toxml())
    return attrs, elements


def parse_xmp_preset(path: Path) -> Preset:
    text = path.read_text(encoding="utf-8", errors="ignore")
    attrs, elements = _parse_full_settings(text)
    return Preset(
        id=uuid.uuid4().hex[:10],
        name=_preset_name(text, path.stem),
        adjustments=_count_adjustments(text),
        source="xmp",
        origin_path=str(path),
        values=_parse_values(text),
        color_profile=_detect_color_profile(text),
        attrs=attrs,
        elements=elements,
    )


def get_preset(preset_id: str) -> Optional[dict]:
    for p in _load_index():
        if p["id"] == preset_id:
            return p
    return None


def _load_index() -> List[dict]:
    if not INDEX.exists():
        return []
    try:
        return json.loads(INDEX.read_text())
    except Exception:
        return []


def _save_index(items: List[dict]) -> None:
    INDEX.write_text(json.dumps(items, indent=2))


def _backfill(items: List[dict]) -> bool:
    """Re-parse origin .xmp to fill fields added after a preset was imported
    (color_profile, values). Returns True if anything changed."""
    changed = False
    for p in items:
        needs = (p.get("color_profile") is None or p.get("values") is None
                 or p.get("attrs") is None or p.get("elements") is None)
        op = p.get("origin_path")
        if needs and op and Path(op).is_file():
            try:
                parsed = parse_xmp_preset(Path(op))
            except Exception:
                continue
            if p.get("color_profile") is None and parsed.color_profile is not None:
                p["color_profile"] = parsed.color_profile; changed = True
            if p.get("values") is None:
                p["values"] = parsed.values; changed = True
            if p.get("attrs") is None:
                p["attrs"] = parsed.attrs; changed = True
            if p.get("elements") is None:
                p["elements"] = parsed.elements; changed = True
    return changed


def list_presets(kind: Optional[str] = None) -> List[dict]:
    items = _load_index()
    if _backfill(items):
        _save_index(items)
    if kind:
        items = [p for p in items if p.get("kind") == kind]
    return items


def import_preset(path: str) -> Preset:
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".xmp":
        raise FileNotFoundError(f"Not an .xmp file: {path}")
    preset = parse_xmp_preset(p)
    items = _load_index()
    items.insert(0, preset.to_dict())
    _save_index(items)
    return preset


def delete_preset(preset_id: str) -> bool:
    items = _load_index()
    new = [p for p in items if p["id"] != preset_id]
    _save_index(new)
    return len(new) != len(items)


def activate_preset(preset_id: str) -> Optional[dict]:
    items = _load_index()
    found = None
    for p in items:
        p["active"] = (p["id"] == preset_id)
        if p["active"]:
            found = p
    _save_index(items)
    return found

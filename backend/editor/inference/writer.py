"""XMP sidecar writer for a predicted develop recipe.

Builds a Camera-Raw XMP from the develop-schema's own `crs:` keys and formats. This is an
ADDITIVE writer — it does not import or modify `app.delivery.catalog_write` / `xmp`; catalog
writing still goes through the existing, unchanged delivery path. White balance is skipped by
default (owned by WB V4). Non-WB sliders are written as absolute Camera-Raw values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from app.training.develop_params import BY_NAME

_WB_KEYS = {"temp_delta", "tint_delta"}


def _fmt(name: str, value: float) -> Optional[str]:
    p = BY_NAME.get(name)
    if p is None:
        return None
    if p.fmt == "exposure":
        return f"{value:+.2f}"
    if p.fmt in ("int", "int_signed", "temp", "tint"):
        return str(int(round(value)))
    return f"{value:.4f}"


def develop_to_crs(develop: Dict[str, float], skip_wb: bool = True) -> Dict[str, str]:
    """{internal_name: value} -> {crs_key: formatted_value}, ready for XMP/catalog."""
    out: Dict[str, str] = {}
    for name, val in develop.items():
        if skip_wb and name in _WB_KEYS:
            continue
        p = BY_NAME.get(name)
        if p is None:
            continue
        s = _fmt(name, val)
        if s is not None:
            out[p.crs] = s
    return out


def write_develop_xmp(out_path: str, develop: Dict[str, float], skip_wb: bool = True) -> Path:
    """Write a minimal, valid Camera-Raw XMP sidecar for `develop`. Returns the path."""
    crs = develop_to_crs(develop, skip_wb=skip_wb)
    attrs = "\n".join(f'    crs:{k}="{v}"' for k, v in crs.items())
    xmp = (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
        '    crs:Version="15.0"\n'
        f'{attrs}>\n'
        '  </rdf:Description>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n')
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(xmp)
    return p

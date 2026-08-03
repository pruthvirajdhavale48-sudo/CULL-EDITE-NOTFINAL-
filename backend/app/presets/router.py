"""FastAPI routes for the Presets store."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import store

router = APIRouter(prefix="/presets", tags=["presets"])


class ImportBody(BaseModel):
    path: str


@router.get("")
def api_list(kind: Optional[str] = None):
    return store.list_presets(kind)


@router.post("/import")
def api_import(body: ImportBody):
    try:
        preset = store.import_preset(body.path)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    return preset.to_dict()


@router.delete("/{preset_id}")
def api_delete(preset_id: str):
    return {"deleted": store.delete_preset(preset_id)}


@router.post("/{preset_id}/activate")
def api_activate(preset_id: str):
    p = store.activate_preset(preset_id)
    if p is None:
        raise HTTPException(404, "preset not found")
    return p


@router.get("/{preset_id}/inspect")
def api_inspect(preset_id: str):
    """Diagnostic: what profile info does this preset's .xmp actually contain?"""
    import re
    from pathlib import Path
    p = store.get_preset(preset_id)
    if not p:
        raise HTTPException(404, "preset not found")
    op = p.get("origin_path")
    if not op or not Path(op).is_file():
        return {"origin_exists": False, "detected": p.get("color_profile")}
    text = Path(op).read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines()
             if "CameraProfile" in ln or "crs:Look" in ln or "crs:Name" in ln]
    return {
        "origin_exists": True,
        "detected": store._detect_color_profile(text),
        "mentions_CameraProfile": "CameraProfile" in text,
        "mentions_Look": "crs:Look" in text,
        "profile_lines": lines[:12],
    }

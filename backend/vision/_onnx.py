"""Shared ONNX-session helper for the weight-gated modules (spec §13: ONNX where possible).

A module points at `models/<name>/` and gets a cached InferenceSession for the first `.onnx`
there, on the configured device — or None when the folder/weight is missing, so the module
degrades to a neutral score instead of raising.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

from .config import weights_dir
from .device import onnx_providers, resolve_device

log = logging.getLogger("cullandedit.vision.onnx")
_SESSIONS: Dict[str, object] = {}


def find_weight(name: str, suffixes=(".onnx",)) -> Optional[Path]:
    d = weights_dir(name)
    if not d.is_dir():
        return None
    for suf in suffixes:
        hits = sorted(d.glob(f"*{suf}"))
        if hits:
            return hits[0]
    return None


def load_session(name: str, device: str = "auto") -> Optional[object]:
    """Cached ORT session for models/<name>/*.onnx, or None if absent/unloadable."""
    if name in _SESSIONS:
        return _SESSIONS[name]
    wp = find_weight(name)
    if wp is None:
        return None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(wp), providers=onnx_providers(resolve_device(device)))
        _SESSIONS[name] = sess
        log.info("vision: loaded %s (%s)", name, wp.name)
        return sess
    except Exception as e:                               # noqa: BLE001
        log.warning("vision: could not load %s (%s)", name, e)
        return None

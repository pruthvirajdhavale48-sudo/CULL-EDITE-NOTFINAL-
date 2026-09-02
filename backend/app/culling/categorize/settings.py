# app/culling/categorize/settings.py
"""User-tunable classification thresholds, global and per project.

FOLLOWS `app/edit_settings.py` EXACTLY — a SPEC of (default, min, max), a JSON file under
DATA_DIR, mtime-cached reads, clamping on both read and write. Nothing new is invented:
that module is how this project already exposes live-tunable knobs.

THE DEFAULTS ARE READ FROM THE TAXONOMY, not written here. The taxonomy is already the
single source of truth for these numbers, and duplicating them would create two places to
disagree. An empty settings file therefore reproduces today's behaviour exactly.

WHY THESE VALUES DO NOT TOUCH THE CACHE. The cache key is
(image content, classifier version, taxonomy version, model, prompt set). No threshold
appears in it, and that is the whole point of section 11: a threshold decides whether a
SCORE becomes an assigned CATEGORY, and the score is what cost money to compute. Moving a
slider re-runs the assignment over cached scores and issues zero model calls.

    model inference   ->   cached raw scores   ->   [thresholds]   ->   assigned categories
    (expensive, cached)                             (free, re-run)

PROJECT OVERRIDES store only what was actually overridden. `effective()` resolves
project override -> global -> taxonomy default, in that order.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from ...config import DATA_DIR
from .taxonomy import load as load_taxonomy

log = logging.getLogger("cullandedit.categorize.settings")

_PATH = Path(os.environ.get("CULLEDIT_CLASSIFY_SETTINGS",
                            Path(DATA_DIR) / "classification_settings.json"))
_LOCK = threading.Lock()
_cache: Optional[dict] = None
_mtime: Optional[float] = None


def _tax_defaults() -> Dict[str, float]:
    """The established values, read from the taxonomy so there is one source of truth."""
    t = load_taxonomy()
    return {
        "enabled": 1.0 if os.environ.get("CULLEDIT_CATEGORIZE", "1") != "0" else 0.0,
        # See MIN_CONFIDENCE_NOTE: 0.0 means "each category's own floor decides", which
        # is exactly today's behaviour. It is a FLOOR ON TOP of those, never a
        # replacement, so raising it can only ever make the system more cautious.
        "min_confidence": 0.0,
        "min_visual": float((t.context or {}).get("min_visual", 0.10)),
        "context_weight": float((t.context or {}).get("context_weight", 0.35)),
        "person_prominence": float((t.prominence or {}).get("primary_min_area", 0.02)),
    }


# key -> (min, max, label, explanation). Defaults come from `_tax_defaults()`.
SPEC: Dict[str, tuple] = {
    "enabled": (0.0, 1.0, "Automatic Classification",
                "Classify photos while culling. Turning this off leaves existing "
                "classifications in place."),
    "min_confidence": (0.0, 1.0, "Minimum Confidence",
                       "Only assign a category when confidence reaches this. Above each "
                       "category's own floor, never below it."),
    "min_visual": (0.0, 1.0, "Visual Confidence",
                   "How much a photo must show on its own before nearby photos are "
                   "allowed to influence it."),
    "context_weight": (0.0, 1.0, "Context Influence",
                       "How much nearby photos can sway an uncertain classification."),
    "person_prominence": (0.0, 0.5, "Person Prominence",
                          "How large a face must be to count as the subject. Prevents "
                          "background people becoming portraits."),
}

# Reported by the API so the UI can explain the one setting whose meaning is not obvious.
MIN_CONFIDENCE_NOTE = (
    "0% means each category uses its own floor from the taxonomy (today's behaviour). "
    "Confidence here is a share of the probability across all candidate categories, so "
    "with 15 events a clear winner measures around 0.48 and an unmatched frame around "
    "0.13. Values above ~0.5 will send most frames to Unsorted."
)


def defaults() -> Dict[str, float]:
    return _tax_defaults()


def _clampv(key: str, value: Any) -> Optional[float]:
    """Clamp to the key's range. Rejects NaN, Infinity and non-numbers (section 8)."""
    if key not in SPEC:
        return None
    lo, hi = SPEC[key][0], SPEC[key][1]
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return min(hi, max(lo, v))


class ValidationError(ValueError):
    """Raised for input the caller should fix rather than have silently clamped."""


def validate(values: dict) -> Dict[str, float]:
    """Strict validation for the API boundary.

    Clamping silently is right for a slider that cannot leave its track; it is wrong for
    an API, where a rejected value should be reported rather than quietly altered. So an
    unknown key or an unusable number raises here, while an in-type out-of-range value is
    clamped to the documented range.
    """
    if not isinstance(values, dict):
        raise ValidationError("settings must be an object")
    unknown = [k for k in values if k not in SPEC]
    if unknown:
        raise ValidationError(f"unknown setting key(s): {', '.join(sorted(unknown))}")
    out: Dict[str, float] = {}
    for k, v in values.items():
        if v is None:
            continue
        cv = _clampv(k, v)
        if cv is None:
            raise ValidationError(f"{k}: {v!r} is not a usable number")
        out[k] = cv
    return out


def _load() -> dict:
    global _cache, _mtime
    try:
        m = _PATH.stat().st_mtime
    except OSError:
        _cache, _mtime = {}, None
        return {}
    if _cache is None or m != _mtime:
        try:
            data = json.loads(_PATH.read_text())
            _cache = data if isinstance(data, dict) else {}
        except Exception:
            _cache = {}
        _mtime = m
    return _cache


def _write(doc: dict) -> None:
    global _cache, _mtime
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    _PATH.write_text(json.dumps(doc, indent=2))
    _cache = doc
    try:
        _mtime = _PATH.stat().st_mtime
    except OSError:
        _mtime = None


# --------------------------------------------------------------------------- global
def snapshot() -> Dict[str, float]:
    """Global settings: saved overrides layered on the taxonomy defaults."""
    out = defaults()
    saved = (_load().get("global") or {})
    for k in SPEC:
        if k in saved:
            cv = _clampv(k, saved[k])
            if cv is not None:
                out[k] = cv
    return out


def save(values: dict) -> Dict[str, float]:
    """Persist global settings. Returns the new full snapshot."""
    clean = validate(values)
    with _LOCK:
        doc = dict(_load())
        g = dict(doc.get("global") or {})
        g.update(clean)
        doc["global"] = g
        _write(doc)
    return snapshot()


def reset_global() -> Dict[str, float]:
    with _LOCK:
        doc = dict(_load())
        doc.pop("global", None)
        _write(doc)
    return snapshot()


# --------------------------------------------------------------------------- project
def project_overrides(job_id: str) -> Dict[str, float]:
    """Only the keys this project actually overrode — never a full copy."""
    return dict((_load().get("projects") or {}).get(str(job_id)) or {})


def save_project(job_id: str, values: dict) -> Dict[str, float]:
    clean = validate(values)
    with _LOCK:
        doc = dict(_load())
        projects = dict(doc.get("projects") or {})
        cur = dict(projects.get(str(job_id)) or {})
        cur.update(clean)
        projects[str(job_id)] = cur
        doc["projects"] = projects
        _write(doc)
    return effective(job_id)


def reset_project(job_id: str) -> Dict[str, float]:
    """Drop this project's overrides. The global settings are untouched."""
    with _LOCK:
        doc = dict(_load())
        projects = dict(doc.get("projects") or {})
        projects.pop(str(job_id), None)
        doc["projects"] = projects
        _write(doc)
    return effective(job_id)


def effective(job_id: Optional[str] = None) -> Dict[str, float]:
    """project override -> global -> taxonomy default, deterministically."""
    out = snapshot()
    if job_id is None:
        return out
    for k, v in project_overrides(job_id).items():
        cv = _clampv(k, v)
        if cv is not None:
            out[k] = cv
    return out


def enabled(job_id: Optional[str] = None) -> bool:
    return effective(job_id).get("enabled", 1.0) >= 0.5


def describe() -> dict:
    """Everything the UI needs to render the panel WITHOUT a second taxonomy copy."""
    d = defaults()
    # Keyed "schema", NOT "settings": the endpoint merges this alongside the VALUES,
    # and naming both "settings" silently overwrote the values with their metadata.
    return {
        "schema": {k: {"min": SPEC[k][0], "max": SPEC[k][1], "label": SPEC[k][2],
                       "help": SPEC[k][3], "default": d[k]}
                   for k in SPEC},
        "min_confidence_note": MIN_CONFIDENCE_NOTE,
        "taxonomy_version": load_taxonomy().version,
    }

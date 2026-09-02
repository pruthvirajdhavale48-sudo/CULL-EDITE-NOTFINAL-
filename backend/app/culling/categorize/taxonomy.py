# app/culling/categorize/taxonomy.py
"""Loader for the categorisation taxonomy.

The taxonomy is DATA. Adding a category — "sangeet", "cake cutting" — means adding an
entry to scene_taxonomy.json with its prompts and its own confidence floor, and nothing
else. No code in this package names a category.

WHERE IT LIVES. The spec asked for `app/config/scene_taxonomy.json`. `app/config` is a
MODULE (app/config.py); creating a directory of that name would shadow it and break every
`from ..config import SETTINGS` in the backend. The file therefore sits beside the code
that reads it, and `CULLEDIT_SCENE_TAXONOMY` overrides the path.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("cullandedit.categorize.taxonomy")

DEFAULT_PATH = Path(__file__).with_name("scene_taxonomy.json")

_lock = threading.Lock()
_cache: Optional["Taxonomy"] = None
_cache_key: Optional[tuple] = None


@dataclass(frozen=True)
class Category:
    """One taxonomy entry. `floor` is this category's OWN confidence floor.

    `subject` is the primary subject a SCENE implies when the frame gives no better
    evidence — "Haldi Decorations" is about decor whatever faces happen to be in shot.
    """
    key: str
    label: str
    floor: float
    prompts: List[str] = field(default_factory=list)
    subject: Optional[str] = None
    scenes: Dict[str, "Category"] = field(default_factory=dict)
    parent: Optional[str] = None


@dataclass(frozen=True)
class Taxonomy:
    version: int
    event: Dict[str, Category]              # events, each carrying its own scenes
    subject: Dict[str, Category]            # primary-subject vocabulary
    photo_type: Dict[str, Category]
    presets: Dict[str, dict]
    default_preset: str
    principal_cues: Dict[str, List[str]]
    segmentation: Dict[str, float]
    thresholds: Dict[str, float]
    context: Dict[str, float]
    prominence: Dict[str, float]
    source: str

    # Back-compat: the v1 field name, still read by the group/posed logic.
    @property
    def group_photo(self) -> Dict[str, float]:
        return self.prominence

    def events_for_preset(self, preset: Optional[str]) -> List[str]:
        """Which events a project's preset admits. An unknown or custom preset admits
        everything rather than nothing — a wrong preset must narrow nothing silently."""
        p = (self.presets or {}).get(preset or self.default_preset)
        keys = list((p or {}).get("events") or [])
        return [k for k in keys if k in self.event] or sorted(self.event)

    def scenes_of(self, event_key: str) -> Dict[str, Category]:
        cat = self.event.get(event_key)
        return dict(cat.scenes) if cat is not None else {}

    def scene_prompts(self, event_key: str) -> tuple[List[str], List[str]]:
        """(prompts, owning scene key) for ONE event's scenes.

        Scoped per event on purpose: scoring 'bride haldi' against a wedding-ceremony
        frame is how Bride Portrait/Bride Haldi confusions get manufactured.
        """
        prompts: List[str] = []
        owners: List[str] = []
        for key in sorted(self.scenes_of(event_key)):
            for pr in self.scenes_of(event_key)[key].prompts:
                prompts.append(pr); owners.append(key)
        return prompts, owners

    def all_scene_keys(self) -> Dict[str, str]:
        """{scene_key: parent_event_key} across the whole taxonomy."""
        out: Dict[str, str] = {}
        for ek, ev in self.event.items():
            for sk in ev.scenes:
                out[sk] = ek
        return out

    # --- prompt bookkeeping ------------------------------------------------
    def event_prompts(self) -> tuple[List[str], List[str]]:
        """(prompts, owning event key per prompt) in a stable order.

        One category contributes several prompts; the scorer needs to know which
        score belongs to which category, so the owner list is returned alongside
        rather than reconstructed by index arithmetic at the call site.
        """
        prompts: List[str] = []
        owners: List[str] = []
        for key in sorted(self.event):
            for p in self.event[key].prompts:
                prompts.append(p)
                owners.append(key)
        return prompts, owners

    def _table(self, axis: str) -> Dict[str, Category]:
        if axis == "event":
            return self.event
        if axis == "photo_type":
            return self.photo_type
        if axis == "scene":
            return {sk: sc for ev in self.event.values() for sk, sc in ev.scenes.items()}
        return self.subject

    def floor_for(self, axis: str, key: str, default: float = 0.0) -> float:
        cat = self._table(axis).get(key)
        return float(cat.floor) if cat is not None else float(default)

    def label_for(self, axis: str, key: str) -> str:
        cat = self._table(axis).get(key)
        return cat.label if cat is not None else key.replace("_", " ").title()


def _category(key: str, raw: dict, parent: Optional[str] = None) -> Category:
    scenes = {sk: _category(sk, sv, parent=key)
              for sk, sv in (raw.get("scenes") or {}).items()
              if not sk.startswith("_")}
    return Category(
        key=key,
        label=str(raw.get("label") or key.replace("_", " ").title()),
        floor=float(raw.get("floor", 0.0)),
        prompts=[str(p) for p in (raw.get("prompts") or [])],
        subject=raw.get("subject") or None,
        scenes=scenes,
        parent=parent,
    )


def _clean(d) -> Dict[str, float]:
    return {k: v for k, v in (d or {}).items() if not str(k).startswith("_")}


def taxonomy_path() -> Path:
    env = os.environ.get("CULLEDIT_SCENE_TAXONOMY")
    return Path(env) if env else DEFAULT_PATH


def load(path: Optional[Path] = None, force: bool = False) -> Taxonomy:
    """Load and cache the taxonomy. Cache keys on (path, mtime), so editing the JSON
    takes effect on the next run without a restart and without a code change."""
    global _cache, _cache_key
    p = Path(path) if path is not None else taxonomy_path()
    try:
        key = (str(p), p.stat().st_mtime_ns)
    except OSError:
        key = (str(p), 0)
    with _lock:
        if not force and _cache is not None and _cache_key == key:
            return _cache
        raw = json.loads(p.read_text(encoding="utf-8"))
        # Keys beginning with "_" are comments and are never categories.
        # v2 renamed the top-level blocks to plurals; v1 files still load.
        ev_raw = raw.get("events") or raw.get("event") or {}
        su_raw = raw.get("subjects") or raw.get("subject") or {}
        pt_raw = raw.get("photo_types") or {}
        events = {k: _category(k, v) for k, v in ev_raw.items() if not k.startswith("_")}
        subjects = {k: _category(k, v) for k, v in su_raw.items() if not k.startswith("_")}
        photo_types = {k: _category(k, v) for k, v in pt_raw.items() if not k.startswith("_")}
        cues = {k: [str(x) for x in v]
                for k, v in (raw.get("principal_cues") or {}).items()
                if not k.startswith("_") and isinstance(v, list)}
        tax = Taxonomy(
            version=int(raw.get("version", 1)),
            event=events,
            subject=subjects,
            principal_cues=cues,
            photo_type=photo_types,
            presets={k: v for k, v in (raw.get("presets") or {}).items()
                     if not str(k).startswith("_")},
            default_preset=str(raw.get("default_preset", "wedding")),
            segmentation=_clean(raw.get("segmentation")),
            thresholds=_clean(raw.get("thresholds")),
            context=_clean(raw.get("context")),
            prominence=_clean(raw.get("prominence") or raw.get("group_photo")),
            source=str(p),
        )
        _cache, _cache_key = tax, key
        log.info("taxonomy v%d loaded from %s (%d events, %d scenes, %d photo types)",
                 tax.version, p.name, len(tax.event), len(tax.all_scene_keys()),
                 len(tax.photo_type))
        return tax

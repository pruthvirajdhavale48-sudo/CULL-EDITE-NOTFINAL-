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
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("cullandedit.categorize.taxonomy")

DEFAULT_PATH = Path(__file__).with_name("scene_taxonomy.json")

_lock = threading.Lock()
_cache: Optional["Taxonomy"] = None
_cache_key: Optional[tuple] = None


@dataclass(frozen=True)
class Category:
    """One taxonomy entry. `floor` is this category's OWN confidence floor."""
    key: str
    label: str
    floor: float
    prompts: List[str]
    principal_split: Optional[Dict[str, str]] = None


@dataclass(frozen=True)
class Taxonomy:
    version: int
    event: Dict[str, Category]
    subject: Dict[str, Category]
    principal_cues: Dict[str, List[str]]
    segmentation: Dict[str, float]
    group_photo: Dict[str, float]
    source: str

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

    def floor_for(self, axis: str, key: str, default: float = 0.0) -> float:
        table = self.event if axis == "event" else self.subject
        cat = table.get(key)
        return float(cat.floor) if cat is not None else float(default)

    def label_for(self, axis: str, key: str) -> str:
        table = self.event if axis == "event" else self.subject
        cat = table.get(key)
        if cat is not None:
            return cat.label
        return key.replace("_", " ").title()


def _category(key: str, raw: dict) -> Category:
    return Category(
        key=key,
        label=str(raw.get("label") or key.replace("_", " ").title()),
        floor=float(raw.get("floor", 0.0)),
        prompts=[str(p) for p in (raw.get("prompts") or [])],
        principal_split=raw.get("principal_split") or None,
    )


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
        events = {k: _category(k, v) for k, v in (raw.get("event") or {}).items()
                  if not k.startswith("_")}
        subjects = {k: _category(k, v) for k, v in (raw.get("subject") or {}).items()
                    if not k.startswith("_")}
        cues = {k: [str(x) for x in v]
                for k, v in (raw.get("principal_cues") or {}).items()
                if not k.startswith("_") and isinstance(v, list)}
        tax = Taxonomy(
            version=int(raw.get("version", 1)),
            event=events,
            subject=subjects,
            principal_cues=cues,
            segmentation={k: v for k, v in (raw.get("segmentation") or {}).items()
                          if not str(k).startswith("_")},
            group_photo={k: v for k, v in (raw.get("group_photo") or {}).items()
                         if not str(k).startswith("_")},
            source=str(p),
        )
        _cache, _cache_key = tax, key
        log.info("taxonomy v%d loaded from %s (%d events, %d subjects)",
                 tax.version, p.name, len(tax.event), len(tax.subject))
        return tax
